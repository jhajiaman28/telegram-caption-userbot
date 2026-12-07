import asyncio
from collections import deque
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import html
import logging
import os
import re
import shutil
import sys
import threading
import time
from typing import List, Optional, Tuple
from telethon import TelegramClient, events, functions, types
from telethon.errors import FloodWaitError, MessageIdInvalidError, MessageNotModifiedError
from telethon.sessions import StringSession
from config import UserbotConfig
from gemini_captioner import GeminiCaptioner

logging.basicConfig(
    format="%(asctime)s - [%(levelname)s] - %(name)s: %(message)s",
    level=logging.INFO,
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("userbot")


# ------------------------------------------------------------------------------
# Built-in Threaded HTTP Healthcheck for Cloud Web Services (Render / Koyeb)
# ------------------------------------------------------------------------------
class HealthCheckHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"Telegram Caption Userbot is Active and Running 24/7!")

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-type", "text/plain; charset=utf-8")
        self.end_headers()

    def log_message(self, format, *args):
        pass


def start_health_server():
    port = int(os.getenv("PORT", "8080"))
    try:
        server = ThreadingHTTPServer(("0.0.0.0", port), HealthCheckHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        logger.info(f"Healthcheck HTTP server listening on port {port}.")
    except Exception as e:
        logger.warning(f"Could not bind HTTP healthcheck on port {port}: {e}")


def cleanup_stale_downloads(download_dir: str):
    if not os.path.exists(download_dir):
        return
    for entry in os.listdir(download_dir):
        full_path = os.path.join(download_dir, entry)
        try:
            if os.path.isdir(full_path):
                shutil.rmtree(full_path)
            else:
                os.remove(full_path)
        except Exception:
            pass


# ------------------------------------------------------------------------------
# Userbot Core Logic
# ------------------------------------------------------------------------------
def init_userbot():
    config = UserbotConfig.from_env()

    if not config.api_id or not config.api_hash:
        logger.error("TELEGRAM_API_ID or TELEGRAM_API_HASH is missing.")
        sys.exit(1)

    if not config.gemini_api_key:
        logger.error("GEMINI_API_KEY is missing.")
        sys.exit(1)

    os.makedirs(config.download_dir, exist_ok=True)
    cleanup_stale_downloads(config.download_dir)
    start_health_server()

    if config.session_string:
        logger.info("Initializing Telethon in Cloud Stateless Mode (StringSession)...")
        session_obj = StringSession(config.session_string)
    else:
        logger.info(f"Initializing Telethon in Local File Mode ({config.session_name}.session)...")
        session_obj = config.session_name

    client = TelegramClient(session_obj, config.api_id, config.api_hash)
    captioner = GeminiCaptioner(config.gemini_api_key)

    active_processing_topics = set()
    processed_recipe_groups = deque(maxlen=150)

    # --------------------------------------------------------------------------
    # Shared Helpers
    # --------------------------------------------------------------------------
    def extract_topic_id(msg) -> Optional[int]:
        if not msg or not getattr(msg, "reply_to", None):
            return None
        return getattr(msg.reply_to, "reply_to_top_id", None) or getattr(msg.reply_to, "reply_to_msg_id", None)

    def _has_mime_prefix(msg, prefix: str) -> bool:
        if not msg or not getattr(msg, "media", None):
            return False
        doc = getattr(msg.media, "document", None)
        if doc and getattr(doc, "mime_type", None):
            return doc.mime_type.startswith(prefix)
        return False

    def is_message_image(msg) -> bool:
        return bool(msg and (msg.photo or _has_mime_prefix(msg, "image/")))

    def is_message_video(msg) -> bool:
        return bool(msg and (msg.video or _has_mime_prefix(msg, "video/")))

    def is_message_audio(msg) -> bool:
        return bool(msg and (msg.audio or msg.voice or _has_mime_prefix(msg, "audio/")))

    def get_msg_mime(msg, fallback: str = "application/octet-stream") -> str:
        if msg and getattr(msg, "file", None) and getattr(msg.file, "mime_type", None):
            return msg.file.mime_type
        if is_message_image(msg):
            return "image/jpeg"
        if is_message_video(msg):
            return "video/mp4"
        if is_message_audio(msg):
            return "audio/ogg"
        return fallback

    def is_within_size_limit(msg) -> bool:
        if not msg or not getattr(msg, "file", None) or not getattr(msg.file, "size", None):
            return True
        size_mb = msg.file.size / (1024 * 1024)
        return size_mb <= config.max_media_mb

    def is_final_title(title: str) -> bool:
        if not title:
            return False
        t = title.lower()
        kw = config.trigger_keyword
        return kw in t or "[final]" in t or "(final)" in t

    async def safe_send(chat, text: str, reply_to: Optional[int] = None, parse_mode: Optional[str] = None):
        chunks = [text[i:i + 4000] for i in range(0, len(text), 4000)] if len(text) > 4096 else [text]
        sent_msg = None
        for idx, chunk in enumerate(chunks):
            for attempt in range(3):
                try:
                    sent_msg = await client.send_message(
                        chat,
                        chunk,
                        parse_mode=parse_mode,
                        reply_to=reply_to if idx == 0 else None
                    )
                    break
                except FloodWaitError as fw:
                    logger.warning(f"FloodWait ({fw.seconds}s) during send_message. Sleeping...")
                    await asyncio.sleep(fw.seconds + 1)
        return sent_msg

    async def safe_edit(msg, text: str, parse_mode: Optional[str] = "html"):
        if not msg:
            return
        try:
            await msg.edit(text, parse_mode=parse_mode)
        except FloodWaitError as fw:
            logger.warning(f"FloodWait ({fw.seconds}s) during edit. Sleeping...")
            await asyncio.sleep(fw.seconds + 1)
            try:
                await msg.edit(text, parse_mode=parse_mode)
            except Exception:
                pass
        except (MessageNotModifiedError, MessageIdInvalidError):
            pass
        except Exception:
            pass

    async def safe_delete(msg):
        if not msg:
            return
        try:
            await msg.delete()
        except Exception:
            pass

    async def get_topic_title(chat, topic_id: int) -> str:
        if not topic_id:
            return ""
        try:
            msg = await client.get_messages(chat, ids=topic_id)
            if msg and hasattr(msg, "action") and hasattr(msg.action, "title"):
                return msg.action.title
        except Exception:
            pass

        try:
            res = await client(functions.channels.GetForumTopicsByIDRequest(
                channel=chat,
                topics=[topic_id]
            ))
            if res and hasattr(res, "topics") and res.topics:
                return res.topics[0].title
        except Exception:
            pass

        return ""

    async def collect_album_messages(chat, target_msg, allow_video: bool = False, allow_audio: bool = False) -> list:
        grouped_id = getattr(target_msg, "grouped_id", None)
        if not grouped_id:
            return [target_msg]

        album = []
        async for m in client.iter_messages(
            chat,
            min_id=max(0, target_msg.id - 15),
            max_id=target_msg.id + 15,
            limit=30
        ):
            if getattr(m, "grouped_id", None) == grouped_id:
                if is_message_image(m) or (allow_video and is_message_video(m)) or (allow_audio and is_message_audio(m)):
                    album.append(m)
        if album:
            album.sort(key=lambda m: m.id)
            return album
        return [target_msg]

    async def is_chat_allowed_for_captions(event) -> bool:
        if not config.allowed_caption_chats:
            return True
        targets = set(config.allowed_caption_chats)
        if event.chat_id is not None and str(event.chat_id).lower() in targets:
            return True
        try:
            chat = await event.get_chat()
            username = getattr(chat, "username", None)
            if username and username.lower() in targets:
                return True
        except Exception:
            pass
        return False

    async def is_user_allowed_for_commands(event) -> bool:
        if not await is_chat_allowed_for_captions(event):
            return False
        if not config.allowed_users:
            return True
        if event.out:
            return True
        targets = set(config.allowed_users)
        if event.sender_id is not None and str(event.sender_id).lower() in targets:
            return True
        try:
            sender = await event.get_sender()
            username = getattr(sender, "username", None)
            if username and username.lower() in targets:
                return True
        except Exception:
            pass
        return False

    async def is_recipe_target_chat(event) -> bool:
        if not config.recipe_target_chats or event.out:
            return False

        targets = set(config.recipe_target_chats)

        # Match chat ID immediately without extra API calls
        if event.chat_id is not None and str(event.chat_id).lower() in targets:
            return True

        # Only match sender_id / sender username in 1-on-1 private DMs (prevents group spam)
        if event.is_private and event.sender_id is not None and str(event.sender_id).lower() in targets:
            return True

        try:
            chat = await event.get_chat()
            username = getattr(chat, "username", None)
            if username and username.lower() in targets:
                return True
        except Exception:
            pass

        if event.is_private:
            try:
                sender = await event.get_sender()
                sender_username = getattr(sender, "username", None)
                if sender_username and sender_username.lower() in targets:
                    return True
            except Exception:
                pass

        return False

    # --------------------------------------------------------------------------
    # Core Processors
    # --------------------------------------------------------------------------
    async def process_recipe_media(event):
        msg = event.message
        chat = await event.get_chat()
        grouped_id = getattr(msg, "grouped_id", None)

        if grouped_id:
            if grouped_id in processed_recipe_groups:
                return
            processed_recipe_groups.append(grouped_id)
            await asyncio.sleep(1.5)

        if not is_within_size_limit(msg):
            logger.info(f"Skipping auto-recipe for message {msg.id}: exceeds MAX_MEDIA_MB ({config.max_media_mb} MB).")
            return

        temp_folder = os.path.join(config.download_dir, f"recipe_{int(time.time())}_{msg.id}")
        os.makedirs(temp_folder, exist_ok=True)
        media_items: List[Tuple[str, str]] = []

        try:
            media_messages = await collect_album_messages(chat, msg, allow_video=True, allow_audio=True)
            caption_text = "\n".join(m.text for m in media_messages if m.text).strip()

            async with client.action(chat, "typing"):
                for m in media_messages:
                    if not is_within_size_limit(m):
                        continue
                    path = await client.download_media(m, file=temp_folder)
                    if path and os.path.exists(path):
                        media_items.append((path, get_msg_mime(m)))

                if not media_items:
                    return

                ingredients = await asyncio.to_thread(
                    captioner.generate_recipe_ingredients,
                    media_items=media_items,
                    caption_text=caption_text,
                    force=False
                )

            if ingredients:
                await safe_send(chat, ingredients, reply_to=msg.id)
                logger.info(f"Replied with recipe ingredients for message {msg.id} in chat {event.chat_id}.")
            else:
                logger.info(f"No recipe detected in message {msg.id} from target chat. Staying silent.")

        except Exception as e:
            logger.error(f"Silent recipe handler error for message {msg.id}: {e}", exc_info=True)
        finally:
            if os.path.exists(temp_folder):
                shutil.rmtree(temp_folder, ignore_errors=True)

    async def process_manual_ingredients(event, reply_msg, extra_note: str = ""):
        chat = await event.get_chat()
        temp_folder = os.path.join(config.download_dir, f"manual_ing_{int(time.time())}_{reply_msg.id}")
        media_items: List[Tuple[str, str]] = []
        status_msg = None

        await safe_delete(event.message)

        try:
            status_msg = await safe_send(
                chat,
                "⏳ <b>Checking recipe &amp; extracting ingredients...</b>",
                reply_to=reply_msg.id,
                parse_mode="html"
            )

            media_messages = []
            if getattr(reply_msg, "grouped_id", None):
                media_messages = await collect_album_messages(chat, reply_msg, allow_video=True, allow_audio=True)
            elif is_message_video(reply_msg) or is_message_image(reply_msg) or is_message_audio(reply_msg):
                media_messages = [reply_msg]

            if media_messages:
                oversized = [m for m in media_messages if not is_within_size_limit(m)]
                if len(oversized) == len(media_messages):
                    await safe_edit(status_msg, f"⚠️ <b>Media exceeds {config.max_media_mb} MB limit.</b>")
                    return

                os.makedirs(temp_folder, exist_ok=True)
                await safe_edit(status_msg, "📥 <b>Downloading media for recipe...</b>")
                for m in media_messages:
                    if not is_within_size_limit(m):
                        continue
                    path = await client.download_media(m, file=temp_folder)
                    if path and os.path.exists(path):
                        media_items.append((path, get_msg_mime(m)))

            caption_parts = [m.text for m in media_messages if m.text] if media_messages else []
            if not media_messages and reply_msg.text:
                caption_parts.append(reply_msg.text)
            if extra_note:
                caption_parts.append(extra_note)
            caption_text = "\n".join(caption_parts).strip()

            if not media_items and not caption_text:
                await safe_edit(status_msg, "⚠️ <b>No media or text found in the replied message.</b>")
                return

            await safe_edit(status_msg, "🧠 <b>Extracting ingredients with Gemini AI...</b>")
            ingredients = await asyncio.to_thread(
                captioner.generate_recipe_ingredients,
                media_items=media_items or None,
                caption_text=caption_text,
                force=True
            )
            if ingredients:
                await safe_send(chat, ingredients, reply_to=reply_msg.id)
                await safe_delete(status_msg)
                logger.info(f"Manual .ing replied to message {reply_msg.id} in chat {event.chat_id}.")
            else:
                await safe_edit(status_msg, "⚠️ <b>No recipe or ingredients found in this message.</b>")

        except Exception as e:
            logger.error(f"Manual .ing error for message {reply_msg.id}: {e}", exc_info=True)
            await safe_edit(
                status_msg,
                f"❌ <b>Ingredient Extraction Failed:</b>\n<code>{html.escape(str(e))}</code>"
            )
        finally:
            if os.path.exists(temp_folder):
                shutil.rmtree(temp_folder, ignore_errors=True)

    async def process_topic_video(chat, topic_id: int, topic_title: str, target_video_msg=None):
        lock_key = (getattr(chat, "id", 0), topic_id)
        if lock_key in active_processing_topics:
            logger.info(f"Topic {lock_key} is already being processed. Skipping duplicate trigger.")
            return

        active_processing_topics.add(lock_key)
        logger.info(f"Processing video for topic {lock_key} ('{topic_title}')...")

        status_msg = None
        temp_folder = os.path.join(config.download_dir, f"video_{getattr(chat, 'id', 0)}_{topic_id}_{int(time.time())}")

        try:
            status_msg = await safe_send(
                chat,
                "⏳ <b>[Final] Detected:</b> Locating video in this topic to generate captions...",
                reply_to=topic_id,
                parse_mode="html"
            )

            if not target_video_msg:
                async for msg in client.iter_messages(chat, reply_to=topic_id, limit=50):
                    if is_message_video(msg):
                        target_video_msg = msg
                        break

            if not target_video_msg:
                await safe_edit(
                    status_msg,
                    "⚠️ <b>Notice:</b> [Final] was detected, but no video file was found in this topic thread."
                )
                return

            if not is_within_size_limit(target_video_msg):
                await safe_edit(
                    status_msg,
                    f"⚠️ <b>Video too large:</b> Exceeds the {config.max_media_mb} MB limit."
                )
                return

            file_size_mb = (target_video_msg.file.size / (1024 * 1024)) if (target_video_msg.file and target_video_msg.file.size) else 0
            await safe_edit(
                status_msg,
                f"📥 <b>Downloading Video ({file_size_mb:.1f} MB)...</b>\n<i>High-speed MTProto cloud stream.</i>"
            )

            os.makedirs(temp_folder, exist_ok=True)
            video_path = await client.download_media(target_video_msg, file=temp_folder)
            if not video_path or not os.path.exists(video_path):
                await safe_edit(status_msg, "❌ <b>Download Error:</b> Failed to download video file.")
                return

            await safe_edit(
                status_msg,
                "🧠 <b>Analyzing Video with Gemini AI...</b>\n<i>Drafting 4 separate platform messages...</i>"
            )

            raw_captions = await asyncio.to_thread(
                captioner.generate_captions,
                (video_path, get_msg_mime(target_video_msg, "video/mp4")),
                topic_context=topic_title
            )
            caption_blocks = [b.strip() for b in raw_captions.split("===SPLIT_MSG===") if b.strip()]

            for block in caption_blocks:
                await safe_send(chat, block, reply_to=target_video_msg.id)
                await asyncio.sleep(0.5)

            await safe_delete(status_msg)
            logger.info(f"Successfully posted {len(caption_blocks)} caption messages for topic {lock_key}!")

        except Exception as gen_err:
            logger.error(f"Error generating captions: {gen_err}", exc_info=True)
            await safe_edit(
                status_msg,
                f"❌ <b>Caption Generation Failed:</b>\n<code>{html.escape(str(gen_err))}</code>"
            )
        finally:
            if os.path.exists(temp_folder):
                shutil.rmtree(temp_folder, ignore_errors=True)
            active_processing_topics.discard(lock_key)

    async def process_topic_photos(chat, topic_id: int, topic_title: str, photo_messages: list):
        if not photo_messages:
            return

        status_msg = None
        temp_folder = os.path.join(config.download_dir, f"album_{getattr(chat, 'id', 0)}_{topic_id}_{int(time.time())}")
        os.makedirs(temp_folder, exist_ok=True)
        image_items: List[Tuple[str, str]] = []

        try:
            status_msg = await safe_send(
                chat,
                f"⏳ <b>Found {len(photo_messages)} Photos!</b> Downloading &amp; analyzing with Gemini AI...",
                reply_to=topic_id,
                parse_mode="html"
            )

            for p_msg in photo_messages:
                if not is_within_size_limit(p_msg):
                    continue
                p_path = await client.download_media(p_msg, file=temp_folder)
                if p_path and os.path.exists(p_path):
                    image_items.append((p_path, get_msg_mime(p_msg, "image/jpeg")))

            if not image_items:
                await safe_edit(status_msg, "❌ <b>Download Error:</b> Failed to download photos.")
                return

            await safe_edit(
                status_msg,
                f"🧠 <b>Analyzing {len(image_items)} Photos with Gemini AI...</b>\n<i>Drafting unified album captions...</i>"
            )

            raw_captions = await asyncio.to_thread(
                captioner.generate_multi_photo_captions,
                image_items,
                topic_context=topic_title
            )
            caption_blocks = [b.strip() for b in raw_captions.split("===SPLIT_MSG===") if b.strip()]

            reply_target_id = photo_messages[0].id
            for block in caption_blocks:
                await safe_send(chat, block, reply_to=reply_target_id)
                await asyncio.sleep(0.5)

            await safe_delete(status_msg)
            logger.info(f"Successfully posted {len(caption_blocks)} photo album caption messages!")

        except Exception as e:
            logger.error(f"Error generating photo album captions: {e}", exc_info=True)
            await safe_edit(
                status_msg,
                f"❌ <b>Photo Caption Generation Failed:</b>\n<code>{html.escape(str(e))}</code>"
            )
        finally:
            if os.path.exists(temp_folder):
                shutil.rmtree(temp_folder, ignore_errors=True)

    async def process_custom_caption(event, custom_instructions: str):
        chat = await event.get_chat()
        topic_id = extract_topic_id(event.message)
        reply_target_id = event.message.id
        topic_title = await get_topic_title(chat, topic_id) if topic_id else ""

        temp_folder = os.path.join(config.download_dir, f"custom_{int(time.time())}_{event.message.id}")
        media_items: List[Tuple[str, str]] = []
        status_msg = None

        try:
            status_msg = await safe_send(
                chat,
                "✍️ <b>Drafting custom caption...</b>",
                reply_to=reply_target_id,
                parse_mode="html"
            )

            reply_msg = await event.get_reply_message()
            context_parts = []
            if topic_title:
                context_parts.append(f"Topic Title: {topic_title}")

            if reply_msg:
                if reply_msg.text:
                    context_parts.append(f"Replied Message Text: {reply_msg.text}")

                if is_message_video(reply_msg):
                    if not is_within_size_limit(reply_msg):
                        await safe_edit(status_msg, f"⚠️ <b>Video exceeds {config.max_media_mb} MB limit.</b>")
                        return
                    os.makedirs(temp_folder, exist_ok=True)
                    await safe_edit(status_msg, "📥 <b>Downloading video for custom caption...</b>")
                    v_path = await client.download_media(reply_msg, file=temp_folder)
                    if v_path and os.path.exists(v_path):
                        media_items.append((v_path, get_msg_mime(reply_msg, "video/mp4")))

                elif is_message_image(reply_msg):
                    os.makedirs(temp_folder, exist_ok=True)
                    await safe_edit(status_msg, "📥 <b>Downloading photo(s) for custom caption...</b>")
                    photo_msgs = await collect_album_messages(chat, reply_msg)
                    for pm in photo_msgs:
                        p_path = await client.download_media(pm, file=temp_folder)
                        if p_path and os.path.exists(p_path):
                            media_items.append((p_path, get_msg_mime(pm, "image/jpeg")))

            await safe_edit(status_msg, "🧠 <b>Generating custom caption with Gemini AI...</b>")
            combined_context = "\n".join(context_parts)
            raw_output = await asyncio.to_thread(
                captioner.generate_custom_caption,
                custom_instructions=custom_instructions,
                media_items=media_items or None,
                topic_context=combined_context
            )

            blocks = [b.strip() for b in raw_output.split("===SPLIT_MSG===") if b.strip()] or [raw_output.strip()]
            for block in blocks:
                await safe_send(chat, block, reply_to=reply_target_id)
                await asyncio.sleep(0.5)

            await safe_delete(status_msg)
            logger.info(f"Successfully generated {len(blocks)} custom caption block(s)!")

        except Exception as e:
            logger.error(f"Error generating custom caption: {e}", exc_info=True)
            await safe_edit(
                status_msg,
                f"❌ <b>Custom Caption Failed:</b>\n<code>{html.escape(str(e))}</code>"
            )
        finally:
            if os.path.exists(temp_folder):
                shutil.rmtree(temp_folder, ignore_errors=True)

    # --------------------------------------------------------------------------
    # Event 1: NewMessage Listener (Auto Recipe + Video Upload + Topic Rename)
    # --------------------------------------------------------------------------
    @client.on(events.NewMessage)
    async def message_handler(event):
        raw_text = (event.raw_text or "").strip()

        # Skip auto-recipe if the message is an explicit bot command
        if not raw_text.startswith((".", "/")) and (
            is_message_video(event.message)
            or is_message_image(event.message)
            or is_message_audio(event.message)
        ):
            if await is_recipe_target_chat(event):
                asyncio.create_task(process_recipe_media(event))
                return

        if is_message_video(event.message) and event.message.reply_to:
            if not await is_chat_allowed_for_captions(event):
                return
            topic_id = extract_topic_id(event.message)
            if topic_id:
                chat = await event.get_chat()
                topic_title = await get_topic_title(chat, topic_id)
                if is_final_title(topic_title):
                    logger.info(f"Video uploaded to [Final] topic {topic_id}! Triggering captions immediately...")
                    asyncio.create_task(process_topic_video(chat, topic_id, topic_title, target_video_msg=event.message))
                    return

        action = getattr(event.message, "action", None)
        if isinstance(action, types.MessageActionTopicEdit):
            new_title = action.title or ""
            if is_final_title(new_title):
                if not await is_chat_allowed_for_captions(event):
                    return
                topic_id = extract_topic_id(event.message) or event.message.id
                chat = await event.get_chat()
                logger.info(f"Triggering auto-captions on rename for topic {topic_id} in {chat.id} ('{new_title}')")
                asyncio.create_task(process_topic_video(chat, topic_id, new_title))

    # --------------------------------------------------------------------------
    # Event 2: Manual Command (.final / /final [optional 1-line hint])
    # --------------------------------------------------------------------------
    @client.on(events.NewMessage(pattern=r"(?is)^[./]final(?:\s+(.*))?$"))
    async def manual_trigger(event):
        if not await is_user_allowed_for_commands(event):
            return
        raw_text = event.raw_text or ""
        match = re.match(r"(?is)^[./]final(?:\s+(.*))?$", raw_text)
        hint = (match.group(1) or "").strip() if match else ""

        chat = await event.get_chat()
        reply_msg = await event.get_reply_message()
        topic_id = extract_topic_id(event.message) or getattr(event.message, "reply_to_msg_id", None) or event.message.id
        context_str = f"User Hint: {hint}" if hint else "Manual Trigger"

        if reply_msg and is_message_video(reply_msg):
            logger.info(f"Manual .final trigger replying directly to video {reply_msg.id} (hint={bool(hint)})")
            asyncio.create_task(process_topic_video(chat, reply_msg.id, context_str, target_video_msg=reply_msg))
            return

        logger.info(f"Manual .final trigger received in topic {topic_id} (hint={bool(hint)})")
        asyncio.create_task(process_topic_video(chat, topic_id, context_str))

    # --------------------------------------------------------------------------
    # Event 3: Manual Command (.photos / .photo / .album / .images)
    # --------------------------------------------------------------------------
    @client.on(events.NewMessage(pattern=r"(?i)^[./](photos?|album|images?)(?:\s|$)"))
    async def manual_photos_trigger(event):
        if not await is_user_allowed_for_commands(event):
            return
        chat = await event.get_chat()
        topic_id = extract_topic_id(event.message) or getattr(event.message, "reply_to_msg_id", None) or event.message.id

        logger.info(f"Manual .photos command triggered in topic {topic_id}")
        ack_msg = await safe_send(
            chat,
            "🔍 <b>Searching for photos in this topic...</b>",
            reply_to=topic_id,
            parse_mode="html"
        )

        try:
            topic_title = await get_topic_title(chat, topic_id) or "Photo Album"
            reply_msg = await event.get_reply_message()
            photo_messages = []

            if reply_msg and getattr(reply_msg, "grouped_id", None):
                photo_messages = await collect_album_messages(chat, reply_msg)
            elif reply_msg and is_message_image(reply_msg):
                photo_messages.append(reply_msg)
                async for m in client.iter_messages(chat, reply_to=topic_id, limit=20):
                    if is_message_image(m) and m.id != reply_msg.id:
                        photo_messages.append(m)
                    if len(photo_messages) >= 10:
                        break
                photo_messages.reverse()
            else:
                async for m in client.iter_messages(chat, reply_to=topic_id, limit=40):
                    if is_message_image(m):
                        photo_messages.append(m)
                    if len(photo_messages) >= 10:
                        break
                photo_messages.reverse()

            if not photo_messages:
                await safe_edit(
                    ack_msg,
                    "⚠️ <b>No photos found:</b> Use <code>.photos</code> in a topic with photos, or reply directly to a photo or album."
                )
                return

            await safe_delete(ack_msg)
            asyncio.create_task(process_topic_photos(chat, topic_id, topic_title, photo_messages))

        except Exception as e:
            logger.error(f"Error in manual_photos_trigger: {e}", exc_info=True)
            await safe_edit(ack_msg, f"❌ <b>Error:</b> <code>{html.escape(str(e))}</code>")

    # --------------------------------------------------------------------------
    # Event 4: Custom Instruction Command (.caption / /caption / .cap)
    # --------------------------------------------------------------------------
    @client.on(events.NewMessage(pattern=r"(?is)^[./](?:caption|cap)(?:\s+(.*))?$"))
    async def custom_caption_trigger(event):
        if not await is_user_allowed_for_commands(event):
            return
        raw_text = event.raw_text or ""
        match = re.match(r"(?is)^[./](?:caption|cap)(?:\s+(.*))?$", raw_text)
        instructions = (match.group(1) or "").strip() if match else ""

        if not instructions:
            await safe_send(
                await event.get_chat(),
                "⚠️ <b>Usage:</b> Write your instructions after <code>.caption</code>\n"
                "Example: <code>.caption Insta caption for ReadSpace on 1 Nov, 3-5 PM at Sanjay Van</code>\n"
                "<i>(You can also reply to a video, photo, or album with this command.)</i>",
                reply_to=event.message.id,
                parse_mode="html"
            )
            return

        logger.info("Custom .caption command triggered.")
        asyncio.create_task(process_custom_caption(event, instructions))

    # --------------------------------------------------------------------------
    # Event 5: Manual Recipe Ingredients Command (.ing / /ing / .recipe)
    # --------------------------------------------------------------------------
    @client.on(events.NewMessage(pattern=r"(?is)^[./](?:ing|ingredients|recipe)(?:\s+(.*))?$"))
    async def manual_ingredients_trigger(event):
        if not await is_user_allowed_for_commands(event):
            return
        reply_msg = await event.get_reply_message()
        if not reply_msg:
            await safe_send(
                await event.get_chat(),
                "⚠️ <b>Usage:</b> Reply to a video, photo, audio, or recipe message with <code>.ing</code> or <code>.recipe</code>.",
                reply_to=event.message.id,
                parse_mode="html"
            )
            return

        raw_text = event.raw_text or ""
        match = re.match(r"(?is)^[./](?:ing|ingredients|recipe)(?:\s+(.*))?$", raw_text)
        extra_note = (match.group(1) or "").strip() if match else ""

        logger.info(f"Manual .ing/.recipe trigger received for message {reply_msg.id}")
        asyncio.create_task(process_manual_ingredients(event, reply_msg, extra_note=extra_note))

    # --------------------------------------------------------------------------
    # Event 6: Status & Help Command (.ping / .help)
    # --------------------------------------------------------------------------
    @client.on(events.NewMessage(pattern=r"(?i)^[./](?:ping|help)(?:\s|$)"))
    async def help_ping_trigger(event):
        if not await is_user_allowed_for_commands(event):
            return
        cmd = (event.raw_text or "").strip().lower()
        chat = await event.get_chat()
        if cmd.startswith((".ping", "/ping")):
            await safe_send(chat, "🟢 <b>Caption Userbot is online!</b>", reply_to=event.message.id, parse_mode="html")
        else:
            await safe_send(
                chat,
                "🤖 <b>Telegram Caption Userbot Commands</b>\n\n"
                "• <code>.final</code> or <code>[Final]</code> topic — Generate 4 video captions\n"
                "• <code>.photos</code> / <code>.album</code> — Generate 3 photo album captions\n"
                "• <code>.caption &lt;instructions&gt;</code> — Custom caption (text or media reply)\n"
                "• <code>.ing</code> / <code>.recipe</code> — Extract bilingual recipe ingredients\n"
                "• <code>.ping</code> — Check bot status",
                reply_to=event.message.id,
                parse_mode="html"
            )

    return client, config


async def main():
    logger.info("Starting Telegram Caption Userbot...")
    client, config = init_userbot()
    await client.connect()

    if config.session_string and not await client.is_user_authorized():
        logger.error("TELEGRAM_SESSION_STRING is invalid or expired. Regenerate it locally and update Render.")
        sys.exit(1)

    if not await client.is_user_authorized():
        await client.start()

    logger.info("Userbot is ONLINE and listening 24/7 for [Final] topics, .photos, .caption, .ing & .help.")
    await client.run_until_disconnected()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Userbot stopped cleanly.")
