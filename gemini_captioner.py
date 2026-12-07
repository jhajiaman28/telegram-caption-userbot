import base64
import logging
import mimetypes
import os
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import requests

logger = logging.getLogger("gemini_captioner")

MediaItem = Union[str, Tuple[str, Optional[str]]]


class GeminiCaptioner:
    """
    Multimodal Caption Generator using Google Gemini API.
    Supports:
    1. Video Short/Reel Analysis (WhatsApp Post, WA Status, Instagram, YouTube Shorts)
    2. Multi-Photo / Album Analysis (WhatsApp Post, WA Status, Instagram Carousel)
    3. Custom Instruction Captions (.caption <instructions>) with or without media
    4. Auto & Forced Recipe Ingredients Extraction
    """
    UPLOAD_URL = "https://generativelanguage.googleapis.com/upload/v1beta/files"
    FILES_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
    INLINE_MAX_BYTES = 8 * 1024 * 1024  # 8 MB raw (~10.7 MB base64) to keep RAM usage low on Render Free

    CANDIDATE_MODELS = [
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite"
    ]

    BANNED_PHRASES_RULE = (
        'NEVER use generic, preachy clichés such as "reflect the truth", "find the truth", '
        '"see the truth", "know the truth", "discover the truth", or "meet your real self". '
        'Express ideas through concrete everyday actions, sharp contrasts, and grounded questions.'
    )

    VIDEO_SYSTEM_PROMPT = f"""
You are Aman Jha's Social Media Content Creator for Acharya Prashant teachings, Vedanta philosophy, Climate Within, Vivekananda Study Circle (VSC), self-awareness, and conscious living.

Watch and listen to the video carefully, extract the core insight or contrast, and generate FOUR separate platform deliverables.

================================================================================
CRITICAL DELIMITER DIRECTIVE (MANDATORY)
================================================================================
Output EXACTLY four distinct blocks separated by this exact delimiter on its own line:
===SPLIT_MSG===
Do NOT add any opening greetings, conversational intro, markdown code fences, or concluding remarks.

================================================================================
CORE STYLE RULES (YOUTH-FRIENDLY, CRISP, ZERO BLOAT)
================================================================================
1. NO ESSAYS, NO FILLER, NO DIVIDERS:
   - Never write long paragraphs, '------' divider lines, '●' bullet lists, or a separate 'Tags:' block.
   - Keep every line sharp, conversational, modern, and youth-friendly.
   - Ask Socratic questions or highlight everyday contradictions without sounding preachy.
2. STRICTLY BANNED PHRASES & CLICHÉS:
   - {BANNED_PHRASES_RULE}
3. CREDITS RULE:
   - If an external creator's @handle or watermark is clearly visible in the video (e.g. @itsmelandsteve), include `credits: @handle` in Instagram and YouTube Description. Otherwise omit it.
4. NO HASHTAGS ON WHATSAPP:
   - Never put #hashtags in WhatsApp Post or WhatsApp Status.

================================================================================
FEW-SHOT EXAMPLES (MATCH THIS EXACT TONE, BREVITY & FORMAT)
================================================================================

--- EXAMPLE A (Announcement / Community Reel) ---
📱 *WHATSAPP POST*
🌿 *VSC and Climate Within poll activity continues!*
Win exciting prizes this month. 🏆

🧠 *Participate actively, deepen your understanding,*
And sharpen your awareness today! ✨
===SPLIT_MSG===
💬 *WHATSAPP STATUS*
🌿 *VSC & Climate Within polls continue!*
Participate, deepen your clarity, and win exciting prizes this month! 🏆✨
===SPLIT_MSG===
📸 *INSTAGRAM*
📚 Reading alone? Not allowed! 😉
Find your right company and let real conversations begin! 🌿💬
Think. Question. Grow together. ✨

#ReadSpace #ClimateWithin #VSC #ReadReflectGrow
===SPLIT_MSG===
▶️ *YOUTUBE SHORTS*
🎯 *Title:*
Reading ALONE vs Reading TOGETHER! 📚✨

📝 *Description:*
Reading alone changes the mind, but reading together transforms life! 💡

Step out of isolation and discover true clarity in a community that thinks and questions together.

#ReadSpace #ClimateWithin #VSC #AcharyaPrashant #ReadReflectGrow

--- EXAMPLE B (Hard-Hitting / Climate / Awareness Reel) ---
📱 *WHATSAPP POST*
💔 *WE'RE MELTING THEIR HOME FOR OUR COMFORT.* 🐼

🌍 For us, climate change is a debate.
*For them, it's survival.*

🔥 _Their home is melting. Our choices must change._ 🌱
===SPLIT_MSG===
💬 *WHATSAPP STATUS*
💔 We are melting their home to build our comfort. 🐼
If our comfort destroys their survival, is it really progress? 🤔
===SPLIT_MSG===
📸 *INSTAGRAM*
💔 WE'RE MELTING THEIR HOME FOR OUR COMFORT. 🐼
For us, climate change is a debate. For them, it's survival.
🌍 Their home. Our choices. Our responsibility.

#AcharyaPrashant #ClimateChange #ClimateWithin #ClimateCrisis #SaveWildlife
===SPLIT_MSG===
▶️ *YOUTUBE SHORTS*
🎯 *Title:*
Melting Their Home for Our Comfort 💔 | The Cost of Climate Change

📝 *Description:*
💔 We're Melting Their Home for Our Comfort 🐼

As Arctic sea ice melts, polar bears face growing threats to their habitat, food, and survival.
🌍 Is our comfort worth the cost of another being's home?

Watch, reflect, and question the choices driving the climate crisis.

#ClimateChange #ClimateWithin #AcharyaPrashant #ClimateCrisis #SaveWildlife

================================================================================
YOUR DELIVERABLE INSTRUCTIONS (APPLY TO CURRENT VIDEO)
================================================================================
Output the 4 blocks separated by ===SPLIT_MSG===:
1. 📱 *WHATSAPP POST* — 20 to 40 words total. Use 2 short emoji-bookended couplets (4 lines) with *bold* on punchy lines, OR 3 crisp single-line micro-stanzas. Zero #hashtags.
2. 💬 *WHATSAPP STATUS* — 1 to 3 ultra-short lines (10 to 30 words total). Punchy, high-contrast, zero #hashtags.
3. 📸 *INSTAGRAM* — STRICTLY MAXIMUM 3 LINES of copy (short, crisp, youth-friendly, Instagram-friendly) + optional `credits: @handle` + 1 line of 3 to 6 clean hashtags.
4. ▶️ *YOUTUBE SHORTS* — 🎯 *Title:* (under 60 chars, 1–2 emojis) and 📝 *Description:* (2 to 3 crisp stanzas, 25 to 50 words, optional `credits: @handle`, and 4 to 7 hashtags).
"""

    PHOTO_SYSTEM_PROMPT = f"""
You are Aman Jha's Social Media Content Creator for Acharya Prashant teachings, Vedanta philosophy, Climate Within, Vivekananda Study Circle (VSC), and ThinkSpace / ReadSpace community events.

Analyze all the provided photos collectively as a single event or carousel, and generate THREE separate platform deliverables separated by `===SPLIT_MSG===` on its own line.
Do NOT add any opening greetings, conversational intro, markdown code fences, or concluding remarks.

================================================================================
STRICTLY BANNED PHRASES & CLICHÉS
================================================================================
- {BANNED_PHRASES_RULE}

================================================================================
FEW-SHOT INSTAGRAM CAROUSEL EXAMPLE (MATCH THIS EXACT VIBE)
================================================================================
📚💭 Beyond Books. Beyond Words. Into Life. ✨
🧠 Fresh perspectives. Meaningful takeaways. Lessons that stay!
👀 What did the attendees think? Swipe to find out! 👉🔥

#ThinkSpace #ReadReflectGrow #LearningBeyondBooks

================================================================================
YOUR DELIVERABLE INSTRUCTIONS (APPLY TO CURRENT PHOTOS)
================================================================================
Output the 3 blocks separated by ===SPLIT_MSG===:
1. 📱 *WHATSAPP POST* — 20 to 40 words total. 2 short emoji-bookended couplets (4 lines) with *bold* on key contrasts, OR 3 crisp single-line micro-stanzas. Zero #hashtags.
2. 💬 *WHATSAPP STATUS* — 1 to 3 ultra-short lines (10 to 30 words total). Zero #hashtags.
3. 📸 *INSTAGRAM* — STRICTLY MAXIMUM 3 LINES of copy (short, crisp, youth-friendly, Instagram-friendly) with a natural swipe hook (e.g., "Swipe to find out! 👉🔥") + 1 line of 3 to 6 clean hashtags.
"""

    CUSTOM_SYSTEM_PROMPT = f"""
You are Aman Jha's Social Media Content Creator for Acharya Prashant teachings, Vedanta philosophy, Climate Within, Vivekananda Study Circle (VSC), ReadSpace, and ThinkSpace.

The user has given you specific instructions and information to build a custom caption (and may also have attached a video or photos).

STYLE GUIDELINES (FOLLOW STRICTLY UNLESS USER SPECIFIES OTHERWISE):
1. Short, crisp, youth-friendly, and modern—zero essays or fluff.
2. STRICTLY BANNED PHRASES: {BANNED_PHRASES_RULE}
3. For Instagram captions: keep the main copy to maximum 3 crisp lines (unless event metadata is provided).
4. If the user provides event details (event name, venue, collaborator, date, time), format them cleanly with emojis just like this:
   🌍 EVENT_NAME | Topic
   📍 Venue
   🤝 Collaborator
   📅 Date
   ⏰ Time
5. Platform formatting:
   - For WhatsApp captions: use single *bold*, keep to 2 short couplets or 3 micro-stanzas, and zero #hashtags.
   - For Telegram captions: use double **bold** (never single *bold*).
6. If the user asks for multiple platforms in one command (e.g., "Insta and WhatsApp both"), separate each platform block with `===SPLIT_MSG===` on its own line. If they ask for a single caption, output ONLY that ready-to-paste caption with no extra chatter or code fences.
"""

    RECIPE_SYSTEM_PROMPT = """
You are a Culinary & Recipe Ingredient Extractor.

Carefully watch/listen to or inspect the provided media (video, photo, or audio) and any attached caption text.

DECISION RULE (CRITICAL):
- If the media is NOT a food recipe, cooking clip, or dish preparation with identifiable ingredients (for example, a casual message, meme, selfie, non-food clip, or unrelated audio), output ONLY this exact single token and nothing else:
NO_RECIPE

OUTPUT FORMAT (WHEN A RECIPE OR FOOD DISH IS DETECTED):
Output ONLY the dish header and ingredient bullets in this exact bilingual format, with NO intro, NO cooking steps, NO outro, and NO markdown code fences:

<DISH NAME IN UPPERCASE> — INGREDIENTS

• <Hindi Name> (<English Name>): <Hindi Quantity & Prep> (<English Quantity & Prep>)

EXACT REFERENCE EXAMPLE:
VEGAN CASHEW COFFEE — INGREDIENTS

• काजू (Cashews): 1 छोटी कटोरी, भीगोए हुए (1 small bowl, soaked)
• पानी (Water): आवश्यकतानुसार (As required)
• चीनी (Sugar): स्वादानुसार (As per taste)
• कॉफ़ी पाउडर (Coffee Powder): 1-2 छोटे चम्मच (1-2 tsp)

RULES:
1. First line must be `<DISH NAME IN UPPERCASE> — INGREDIENTS` followed by one blank line.
2. Every ingredient line must start with `• ` followed by `<Hindi Name> (<English Name>): <Hindi Quantity & Prep> (<English Quantity & Prep>)`.
3. BOTH the ingredient name AND the quantity/prep must include Hindi followed by English in parentheses (for example: `1-2 छोटे चम्मच (1-2 tsp)`, `आवश्यकतानुसार (As required)`, `स्वादानुसार (As per taste)`, `1 छोटी कटोरी, भीगोए हुए (1 small bowl, soaked)`).
4. Use simple, everyday Hindi words (e.g. कटोरी, छोटे चम्मच, स्वादानुसार, आवश्यकतानुसार) paired with clear, concise English equivalents in parentheses.
5. Never invent ingredients that are not shown or mentioned in the media/text. If exact quantities are not stated, give reasonable observed estimates only when clearly visible, or state `स्वादानुसार (As per taste)` / `आवश्यकतानुसार (As required)`.
"""

    def __init__(self, api_key: str):
        cleaned_key = (api_key or "").strip().strip('"').strip("'")
        if not cleaned_key:
            raise ValueError("Gemini API Key is required.")
        self.api_key = cleaned_key
        self.session = requests.Session()

    def _resolve_mime_type(self, file_path: str, explicit_mime: Optional[str], default_mime: str) -> str:
        if explicit_mime and explicit_mime != "application/octet-stream":
            return explicit_mime
        guessed, _ = mimetypes.guess_type(file_path)
        if guessed:
            return guessed
        ext = os.path.splitext(file_path)[1].lower()
        ext_map = {
            ".oga": "audio/ogg",
            ".ogg": "audio/ogg",
            ".opus": "audio/ogg",
            ".m4a": "audio/mp4",
            ".aac": "audio/aac",
            ".webp": "image/webp",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".mp4": "video/mp4",
            ".mov": "video/quicktime",
            ".webm": "video/webm",
        }
        return ext_map.get(ext, default_mime)

    def _build_inline_part(self, file_path: str, mime_type: str) -> Dict[str, Any]:
        with open(file_path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode("utf-8")
        return {"inline_data": {"mime_type": mime_type, "data": encoded}}

    def _prepare_media_parts(
        self,
        media_items: Optional[List[MediaItem]],
        default_mime: str = "application/octet-stream"
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        """Send media inline if total size <= 8 MB, otherwise use Gemini Files API."""
        if not media_items:
            return [], []

        normalized: List[Tuple[str, str]] = []
        for item in media_items:
            if isinstance(item, tuple):
                path, explicit_mime = item
            else:
                path, explicit_mime = item, None
            mime = self._resolve_mime_type(path, explicit_mime, default_mime)
            normalized.append((path, mime))

        total_size = sum(os.path.getsize(p) for p, _ in normalized)
        parts: List[Dict[str, Any]] = []
        uploaded_names: List[str] = []

        if total_size <= self.INLINE_MAX_BYTES:
            logger.info(f"Sending {len(normalized)} file(s) inline ({total_size / (1024*1024):.2f} MB total).")
            for path, mime in normalized:
                parts.append(self._build_inline_part(path, mime))
        else:
            for path, mime in normalized:
                file_info = self._upload_file(path, mime_type=mime)
                if file_info.get("name"):
                    uploaded_names.append(file_info["name"])
                parts.append({
                    "file_data": {
                        "mime_type": file_info.get("mimeType", mime),
                        "file_uri": file_info.get("uri")
                    }
                })
        return parts, uploaded_names

    def _upload_file(self, file_path: str, mime_type: str = "application/octet-stream") -> Dict[str, Any]:
        """Upload any file (video, image, or audio) to Gemini File API using resumable protocol."""
        file_size = os.path.getsize(file_path)
        display_name = os.path.basename(file_path)
        logger.info(f"Initiating Gemini upload for '{display_name}' ({file_size / (1024*1024):.2f} MB, {mime_type})...")

        headers = {
            "X-Goog-Upload-Protocol": "resumable",
            "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(file_size),
            "X-Goog-Upload-Header-Content-Type": mime_type,
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key
        }
        metadata = {"file": {"display_name": display_name}}
        start_res = self.session.post(
            self.UPLOAD_URL,
            headers=headers,
            json=metadata,
            timeout=30
        )
        if not start_res.ok:
            raise RuntimeError(f"Gemini upload init failed ({start_res.status_code}): {start_res.text}")

        upload_url = start_res.headers.get("X-Goog-Upload-URL")
        if not upload_url:
            raise RuntimeError("Failed to obtain Gemini resumable upload URL.")

        upload_headers = {
            "Content-Length": str(file_size),
            "X-Goog-Upload-Offset": "0",
            "X-Goog-Upload-Command": "upload, finalize"
        }
        with open(file_path, "rb") as f:
            finish_res = self.session.post(upload_url, headers=upload_headers, data=f, timeout=180)
            if not finish_res.ok:
                raise RuntimeError(f"Gemini file upload failed ({finish_res.status_code}): {finish_res.text}")

        file_info = finish_res.json().get("file", {})
        file_uri = file_info.get("uri")
        file_name = file_info.get("name")
        if not file_uri or not file_name:
            raise RuntimeError(f"Gemini upload succeeded but returned incomplete file metadata: {finish_res.text}")

        logger.info(f"Uploaded successfully. File URI: {file_uri}, Name: {file_name}")
        self._wait_for_processing(file_name)
        return file_info

    def _wait_for_processing(self, file_name: str, max_wait: int = 180):
        """Poll file state with progressive backoff until Gemini finishes media processing."""
        logger.info("Waiting for Gemini to process uploaded media...")
        start_time = time.time()

        clean_name = file_name if not file_name.startswith("files/") else file_name[6:]
        url = f"{self.FILES_BASE_URL}/files/{clean_name}"
        headers = {"x-goog-api-key": self.api_key}
        sleep_intervals = [1, 2, 3, 5]
        attempt = 0

        while time.time() - start_time < max_wait:
            res = self.session.get(url, headers=headers, timeout=30)
            if not res.ok:
                raise RuntimeError(f"Gemini file status check failed ({res.status_code}): {res.text}")
            data = res.json()
            state = data.get("state")
            if state == "ACTIVE":
                logger.info("Media processing complete (ACTIVE).")
                return
            elif state == "FAILED":
                raise RuntimeError("Gemini failed to process uploaded media.")
            delay = sleep_intervals[min(attempt, len(sleep_intervals) - 1)]
            attempt += 1
            time.sleep(delay)
        logger.warning("Media processing wait timeout reached, proceeding to prompt.")

    def _delete_uploaded_files(self, file_names: List[str]):
        """Best-effort cleanup of uploaded files from Gemini Files API."""
        headers = {"x-goog-api-key": self.api_key}
        for file_name in file_names:
            try:
                clean_name = file_name if not file_name.startswith("files/") else file_name[6:]
                url = f"{self.FILES_BASE_URL}/files/{clean_name}"
                self.session.delete(url, headers=headers, timeout=15)
            except Exception:
                pass

    def _generate_with_system(
        self,
        system_prompt: str,
        user_text: str,
        media_items: Optional[List[MediaItem]] = None,
        default_mime: str = "application/octet-stream",
        temperature: float = 0.4,
        max_tokens: int = 2000
    ) -> str:
        parts, uploaded_names = self._prepare_media_parts(media_items, default_mime=default_mime)
        parts.append({"text": user_text})

        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "generationConfig": {
                "temperature": temperature,
                "topP": 0.85,
                "maxOutputTokens": max_tokens
            }
        }
        try:
            return self._call_gemini_models(payload)
        finally:
            if uploaded_names:
                self._delete_uploaded_files(uploaded_names)

    def generate_captions(self, video_item: MediaItem, topic_context: str = "") -> str:
        """Analyze video and return 4 platform blocks separated by ===SPLIT_MSG===."""
        user_content = (
            "Analyze this video carefully and generate all 4 platform blocks separated by ===SPLIT_MSG===. "
            "Keep every block short, crisp, youth-friendly, and strictly aligned with the examples (Instagram max 3 lines + hashtags)."
        )
        if topic_context:
            user_content += f"\nTopic / Context: {topic_context}"

        return self._generate_with_system(
            system_prompt=self.VIDEO_SYSTEM_PROMPT,
            user_text=user_content,
            media_items=[video_item],
            default_mime="video/mp4",
            temperature=0.4,
            max_tokens=2000
        )

    def generate_multi_photo_captions(self, image_items: List[MediaItem], topic_context: str = "") -> str:
        """Analyze multiple photos and return 3 platform blocks separated by ===SPLIT_MSG===."""
        user_content = (
            f"Analyze these {len(image_items)} photos collectively as a single event/carousel and generate all 3 platform blocks separated by ===SPLIT_MSG===. "
            "Keep Instagram strictly maximum 3 lines + hashtags, youth-friendly, and crisp."
        )
        if topic_context:
            user_content += f"\nTopic / Context: {topic_context}"

        return self._generate_with_system(
            system_prompt=self.PHOTO_SYSTEM_PROMPT,
            user_text=user_content,
            media_items=image_items,
            default_mime="image/jpeg",
            temperature=0.4,
            max_tokens=1800
        )

    def generate_custom_caption(
        self,
        custom_instructions: str,
        media_items: Optional[List[MediaItem]] = None,
        topic_context: str = ""
    ) -> str:
        """Generate a custom caption from user instructions, optionally paired with video/photos."""
        prompt_text = f"User Instructions & Information:\n{custom_instructions.strip()}"
        if topic_context:
            prompt_text += f"\n\nAdditional Topic / Thread Context:\n{topic_context}"

        return self._generate_with_system(
            system_prompt=self.CUSTOM_SYSTEM_PROMPT,
            user_text=prompt_text,
            media_items=media_items,
            default_mime="image/jpeg",
            temperature=0.45,
            max_tokens=2000
        )

    def generate_recipe_ingredients(
        self,
        media_items: Optional[List[MediaItem]] = None,
        caption_text: str = "",
        force: bool = False
    ) -> Optional[str]:
        """Analyze video/photo/audio (or text) for a recipe and return formatted ingredients or None."""
        if force:
            prompt_text = (
                "The user explicitly requested the ingredients list for this food/recipe message. "
                "Extract every identifiable dish ingredient from the attached media and/or text in the exact bilingual format "
                "(Hindi Name (English Name): Hindi Quantity & Prep (English Quantity & Prep)). "
                "Output NO_RECIPE only if there is genuinely no food or dish present at all."
            )
        else:
            prompt_text = (
                "Inspect the attached media (video, photo, or audio) and any accompanying text. "
                "If it presents a food recipe or dish, extract the ingredients list in the exact bilingual format "
                "(Hindi Name (English Name): Hindi Quantity & Prep (English Quantity & Prep)). "
                "If it is NOT a recipe or food preparation, output strictly NO_RECIPE."
            )

        if caption_text and caption_text.strip():
            prompt_text += f"\n\nMessage Caption / Text:\n{caption_text.strip()}"

        result = self._generate_with_system(
            system_prompt=self.RECIPE_SYSTEM_PROMPT,
            user_text=prompt_text,
            media_items=media_items,
            default_mime="video/mp4",
            temperature=0.2,
            max_tokens=1800
        ).strip()

        if not result or result.upper().startswith("NO_RECIPE"):
            return None
        return result

    def _call_gemini_models(self, payload: Dict[str, Any]) -> str:
        """Helper to invoke candidate Gemini models with smart fallback and error surfacing."""
        last_error = "No response received from Gemini."
        for model in self.CANDIDATE_MODELS:
            generate_url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key
            }
            logger.info(f"Attempting generation with model '{model}'...")

            try:
                response = self.session.post(generate_url, json=payload, headers=headers, timeout=90)
                if response.status_code == 200:
                    res_json = response.json()
                    candidates = res_json.get("candidates", [])
                    if candidates:
                        parts = candidates[0].get("content", {}).get("parts", [])
                        output_text = "".join([p.get("text", "") for p in parts]).strip()
                        if output_text:
                            logger.info(f"Successfully generated output using '{model}'!")
                            return output_text
                        finish_reason = candidates[0].get("finishReason", "EMPTY_PARTS")
                        last_error = f"Model '{model}' returned empty output (finishReason={finish_reason})."
                    else:
                        block_reason = res_json.get("promptFeedback", {}).get("blockReason", "NO_CANDIDATES")
                        last_error = f"Model '{model}' returned no candidates (reason={block_reason})."
                    logger.warning(last_error)
                    continue

                if response.status_code in (400, 401, 403):
                    # Non-retryable client/auth/argument errors: fail fast instead of burning 4x calls
                    raise RuntimeError(f"Gemini rejected request ({response.status_code}): {response.text}")

                if response.status_code in (429, 503):
                    logger.warning(f"Model '{model}' returned {response.status_code}. Backing off 2s before fallback...")
                    last_error = f"{response.status_code} - {response.text}"
                    time.sleep(2)
                    continue

                if response.status_code == 404:
                    logger.warning(f"Model '{model}' returned 404. Falling back to next model...")
                else:
                    logger.error(f"Error from '{model}': {response.status_code} - {response.text}")
                last_error = f"{response.status_code} - {response.text}"
                continue

            except RuntimeError:
                raise
            except Exception as req_err:
                logger.warning(f"Request failed for model '{model}': {req_err}")
                last_error = str(req_err)
                continue

        raise RuntimeError(f"All candidate Gemini models failed to generate content. Details: {last_error}")
