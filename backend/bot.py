import asyncio
from collections import OrderedDict
import html
import logging
import os
from pathlib import Path
import re
import tempfile
from typing import Any
import uuid

from telegram import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Update,
)
from telegram.constants import ChatAction, ParseMode
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from .audio_utils import AudioDecodeError, decode_audio_to_pcm, get_audio_duration
from .config import SAMPLE_RATE
from .database import FingerprintDB
from .fingerprint import generate_fingerprints
from .recognizer import run_hybrid_recognition
from .soundcloud_service import (
    download_soundcloud_track,
    is_valid_soundcloud_url,
    resolve_soundcloud_urls,
    search_soundcloud,
)

logger = logging.getLogger(__name__)

# Telegram standard Bot API download limit is 20 MB
MAX_TG_FILE_BYTES = 20 * 1024 * 1024
SC_URL_PATTERN = re.compile(
    r"https?://(?:(?:www|m|on)\.)?(?:soundcloud\.com|snd\.click)/\S+",
    re.IGNORECASE,
)

MODE_LABELS = {
    "hybrid": "مدمج (البصمة المحلية ← Shazam + SoundCloud)",
    "local": "البصمة الصوتية المحلية فقط",
    "shazam": "Shazam + SoundCloud فقط",
}


class _ShortUrlStore:
    """Bounded in-memory map so inline callback_data stays well under Telegram's 64-byte limit."""

    def __init__(self, max_items: int = 300):
        self._max = max_items
        self._data: OrderedDict[str, str] = OrderedDict()

    def put(self, url: str) -> str:
        key = uuid.uuid4().hex[:10]
        self._data[key] = url
        self._data.move_to_end(key)
        while len(self._data) > self._max:
            self._data.popitem(last=False)
        return key

    def get(self, key: str) -> str | None:
        return self._data.get(key)


def _format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds or 0)))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs}:{mins:02d}:{secs:02d}"
    return f"{mins}:{secs:02d}"


def _esc(val: Any) -> str:
    return html.escape(str(val or ""))


def _extract_sc_url(text: str) -> str | None:
    if not text:
        return None
    match = SC_URL_PATTERN.search(text)
    if not match:
        return None
    candidate = match.group(0).rstrip(".,);]>'\"")
    return candidate if is_valid_soundcloud_url(candidate) else None


def _index_file_sync(
    db: FingerprintDB,
    file_path: Path,
    meta: dict[str, Any],
    source_type: str,
) -> dict[str, Any]:
    samples = decode_audio_to_pcm(file_path, sample_rate=SAMPLE_RATE)
    duration_sec = (
        float(meta.get("duration_sec") or 0.0)
        or get_audio_duration(file_path)
        or (samples.size / SAMPLE_RATE)
    )
    fingerprints = generate_fingerprints(samples, sample_rate=SAMPLE_RATE)
    if len(fingerprints) < 15:
        raise ValueError("الملف الصوتي قصير أو صامت ولا يحتوي على بصمات كافية.")
    return db.add_track_with_fingerprints(
        title=meta.get("title") or "تراك من SoundCloud",
        artist=meta.get("artist") or "",
        soundcloud_url=meta.get("soundcloud_url") or "",
        artwork_url=meta.get("artwork_url") or "",
        duration_sec=duration_sec,
        source_type=source_type,
        fingerprints=fingerprints,
    )


def format_recognition_message(
    result: dict[str, Any],
    url_store: _ShortUrlStore,
) -> tuple[str, InlineKeyboardMarkup | None, str]:
    """Build (HTML text, inline keyboard, artwork_url) from run_hybrid_recognition output."""
    if not result.get("matched"):
        msg = result.get("message") or "مقدرناش نتعرف على المقطع ده."
        lines = [
            "<b>ملقيناش تطابق للمقطع ده</b>",
            "",
            _esc(msg),
            "",
            "💡 لو هو ريمكس أو تراك حصري على SoundCloud، ابعتلي رابطه مباشرة عشان أحفظ بصمته.",
        ]
        return "\n".join(lines), None, ""

    tr = result.get("track") or {}
    is_local = result.get("method") == "local_fingerprint"
    conf_pct = int(round(float(tr.get("confidence") or 0.0) * 100))
    method_label = "بصمة صوتية محلية" if is_local else "Shazam + SoundCloud"
    sc_url = (tr.get("soundcloud_url") or "").strip()
    artwork_url = (tr.get("artwork_url") or "").strip()
    sc_results = result.get("soundcloud_results") or []

    lines = [
        f"<b>{_esc(tr.get('title') or 'بدون عنوان')}</b>",
        f"🎤 {_esc(tr.get('artist') or 'فنان غير محدد')}",
        "",
        f"🔎 المصدر: <b>{method_label}</b>",
        f"📊 نسبة الثقة: <code>{conf_pct}%</code>",
    ]
    if is_local and float(tr.get("offset_sec") or 0.0) > 0:
        lines.append(f"⏱ المقطع بدأ عند: <code>{_format_duration(tr['offset_sec'])}</code>")
    if float(tr.get("duration_sec") or 0.0) > 0:
        lines.append(f"⏳ المدة: <code>{_format_duration(tr['duration_sec'])}</code>")
    if is_local and tr.get("aligned_hashes"):
        lines.append(f"🧩 بصمات متطابقة: <code>{int(tr['aligned_hashes'])}</code>")
    if tr.get("genre"):
        lines.append(f"🎵 التصنيف: {_esc(tr['genre'])}")
    if tr.get("year"):
        lines.append(f"📅 السنة: <code>{_esc(tr['year'])}</code>")

    # Show up to 3 extra SoundCloud results if available
    extra_sc = [
        item for item in sc_results
        if item.get("soundcloud_url") and item.get("soundcloud_url") != sc_url
    ][:3]
    if extra_sc:
        lines.append("")
        lines.append("<b>نتائج تانية على SoundCloud:</b>")
        for idx, item in enumerate(extra_sc, start=1):
            dur = f" ({_format_duration(item['duration_sec'])})" if item.get("duration_sec") else ""
            lines.append(
                f"{idx}. <a href=\"{_esc(item['soundcloud_url'])}\">{_esc(item['title'])}</a>{dur}"
            )

    buttons: list[list[InlineKeyboardButton]] = []
    if sc_url:
        buttons.append([InlineKeyboardButton("فتح على SoundCloud ↗", url=sc_url)])
    action_row: list[InlineKeyboardButton] = []
    if sc_url and not is_local:
        key = url_store.put(sc_url)
        action_row.append(InlineKeyboardButton("💾 احفظ بصمته محلياً", callback_data=f"idx:{key}"))
    if tr.get("shazam_url"):
        action_row.append(InlineKeyboardButton("عرض على Shazam", url=tr["shazam_url"]))
    if action_row:
        buttons.append(action_row)

    markup = InlineKeyboardMarkup(buttons) if buttons else None
    return "\n".join(lines), markup, artwork_url


def build_bot_application(
    token: str,
    db: FingerprintDB | None = None,
) -> Application:
    """Create and configure the python-telegram-bot Application."""
    if not token or not token.strip():
        raise ValueError("TELEGRAM_BOT_TOKEN مفقود.")

    database = db or FingerprintDB()
    url_store = _ShortUrlStore()
    user_modes: dict[int, str] = {}

    def get_mode(user_id: int | None) -> str:
        if user_id is None:
            return "hybrid"
        return user_modes.get(user_id, "hybrid")

    async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_message:
            return
        stats = database.get_stats()
        text = (
            "أهلاً بيك في <b>صدى كلاود</b> 🎧\n\n"
            "ابعتلي أي حاجة من دول وأنا أطلعلك اسم الأغنية على <b>SoundCloud</b>:\n"
            "• 🎙 <b>ريكورد صوتي (Voice Note)</b> وانت مشغل الأغنية\n"
            "• 🎵 <b>ملف صوت أو فيديو</b> (أو فيديو دائري)\n"
            "• 🔗 <b>رابط تراك أو بلاي ليست من SoundCloud</b> عشان أحفظ بصمته وأعرفه حتى لو ريمكس حصري!\n\n"
            "<b>الأوامر السريعة:</b>\n"
            "/mode — تغيير وضع التعرف\n"
            "/find اسم الأغنية — بحث مباشر في SoundCloud\n"
            "/stats — إحصائيات مكتبة البصمات\n"
            "/list — عرض التراكات المحفوظة\n"
            "/del رقم — حذف تراك من المكتبة\n\n"
            f"📦 محفوظ حالياً: <code>{stats['track_count']}</code> تراك "
            f"(<code>{stats['total_fingerprints']:,}</code> بصمة)."
        )
        await update.effective_message.reply_text(
            text,
            parse_mode=ParseMode.HTML,
            disable_web_page_preview=True,
        )

    async def cmd_mode(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_message or not update.effective_user:
            return
        cur = get_mode(update.effective_user.id)
        keyboard = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton(
                        f"{'✅ ' if cur == 'hybrid' else ''}مدمج (الأفضل)",
                        callback_data="mode:hybrid",
                    )
                ],
                [
                    InlineKeyboardButton(
                        f"{'✅ ' if cur == 'local' else ''}البصمة المحلية فقط",
                        callback_data="mode:local",
                    )
                ],
                [
                    InlineKeyboardButton(
                        f"{'✅ ' if cur == 'shazam' else ''}Shazam + SoundCloud فقط",
                        callback_data="mode:shazam",
                    )
                ],
            ]
        )
        await update.effective_message.reply_text(
            f"الوضع الحالي:\n<b>{_esc(MODE_LABELS[cur])}</b>\n\nاختار الوضع اللي يناسبك:",
            parse_mode=ParseMode.HTML,
            reply_markup=keyboard,
        )

    async def cmd_stats(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_message:
            return
        stats = database.get_stats()
        text = (
            "<b>📊 إحصائيات مكتبة البصمات</b>\n\n"
            f"• عدد التراكات: <code>{stats['track_count']}</code>\n"
            f"• إجمالي البصمات: <code>{stats['total_fingerprints']:,}</code>\n"
            f"• إجمالي المدة المفهرسة: <code>{_format_duration(stats['total_duration_sec'])}</code>\n"
            f"• عدد عمليات التعرف المسجّلة: <code>{stats['history_count']}</code>"
        )
        await update.effective_message.reply_text(text, parse_mode=ParseMode.HTML)

    async def cmd_list(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_message:
            return
        tracks = database.list_tracks()
        if not tracks:
            await update.effective_message.reply_text(
                "المكتبة لسه فاضية. ابعتلي رابط تراك أو بلاي ليست من SoundCloud عشان أضيفه!"
            )
            return
        lines = ["<b>🗂 آخر التراكات المفهرسة:</b>", ""]
        for tr in tracks[:20]:
            title = _esc(tr["title"])
            if tr.get("soundcloud_url"):
                name = f"<a href=\"{_esc(tr['soundcloud_url'])}\">{title}</a>"
            else:
                name = title
            lines.append(
                f"<code>#{tr['id']}</code> {name} — {_format_duration(tr['duration_sec'])}"
            )
        if len(tracks) > 20:
            lines.append(f"\n… وفيه {len(tracks) - 20} تراك تانيين.")
        lines.append("\nلحذف تراك ابعت: <code>/del رقم</code>")
        await update.effective_message.reply_text(
            "\n".join(lines),
            parse_mode=ParseMode.HTML,
            disable_web_page_preview=True,
        )

    async def cmd_del(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_message:
            return
        if not context.args or not context.args[0].isdigit():
            await update.effective_message.reply_text("استخدم الأمر كده: <code>/del 1</code>", parse_mode=ParseMode.HTML)
            return
        track_id = int(context.args[0])
        if database.delete_track(track_id):
            await update.effective_message.reply_text(f"✅ تم حذف التراك رقم <code>#{track_id}</code> وبصماته.", parse_mode=ParseMode.HTML)
        else:
            await update.effective_message.reply_text("ملقيتش تراك بالرقم ده.")

    async def cmd_find(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_message:
            return
        query = " ".join(context.args or []).strip()
        if not query:
            await update.effective_message.reply_text("اكتب اسم الأغنية بعد الأمر، مثلاً:\n<code>/find عمرو دياب تملي معاك</code>", parse_mode=ParseMode.HTML)
            return
        wait_msg = await update.effective_message.reply_text("🔎 جاري البحث في SoundCloud...")
        try:
            results = await asyncio.to_thread(search_soundcloud, query, 5)
        except Exception as exc:
            await wait_msg.edit_text(f"تعذر البحث في SoundCloud: {exc.__class__.__name__}")
            return
        if not results:
            await wait_msg.edit_text("مفيش نتائج مطابقة على SoundCloud.")
            return
        lines = [f"<b>نتائج البحث عن:</b> {_esc(query)}", ""]
        buttons: list[list[InlineKeyboardButton]] = []
        for idx, item in enumerate(results, start=1):
            dur = _format_duration(item.get("duration_sec") or 0.0)
            lines.append(
                f"{idx}. <a href=\"{_esc(item['soundcloud_url'])}\">{_esc(item['title'])}</a> — {_esc(item.get('artist') or 'SoundCloud')} ({dur})"
            )
            key = url_store.put(item["soundcloud_url"])
            buttons.append(
                [
                    InlineKeyboardButton(f"فتح #{idx} ↗", url=item["soundcloud_url"]),
                    InlineKeyboardButton(f"💾 حفظ #{idx}", callback_data=f"idx:{key}"),
                ]
            )
        await wait_msg.edit_text(
            "\n".join(lines),
            parse_mode=ParseMode.HTML,
            reply_markup=InlineKeyboardMarkup(buttons),
            disable_web_page_preview=True,
        )

    async def _index_sc_url_with_status(
        message,
        sc_url: str,
        max_tracks: int = 10,
    ) -> None:
        status_msg = await message.reply_text("⏳ جاري قراءة الرابط من SoundCloud وبناء البصمة الصوتية...")
        try:
            entries = await asyncio.to_thread(resolve_soundcloud_urls, sc_url, max_tracks)
        except Exception as exc:
            await status_msg.edit_text(f"❌ تعذر قراءة الرابط: {_esc(str(exc)[:220])}", parse_mode=ParseMode.HTML)
            return

        if not entries:
            await status_msg.edit_text("ملقيناش تراكات داخل الرابط ده.")
            return

        indexed = 0
        skipped = 0
        failed_msgs: list[str] = []

        for idx, entry in enumerate(entries, start=1):
            url = entry["soundcloud_url"]
            if database.find_track_by_url(url):
                skipped += 1
                continue
            if len(entries) > 1:
                try:
                    await status_msg.edit_text(
                        f"⏳ جاري فهرسة {idx}/{len(entries)}: {_esc(entry['title'])}",
                        parse_mode=ParseMode.HTML,
                    )
                except Exception:
                    pass
            with tempfile.TemporaryDirectory(prefix="tg_sc_dl_") as tmp:
                try:
                    audio_path, meta = await asyncio.to_thread(download_soundcloud_track, url, Path(tmp))
                    await asyncio.to_thread(_index_file_sync, database, audio_path, meta, "soundcloud")
                    indexed += 1
                except Exception as exc:
                    failed_msgs.append(f"• {_esc(entry['title'])}: {_esc(str(exc)[:140])}")

        stats = database.get_stats()
        summary = [
            f"✅ <b>خلصت الفهرسة!</b>",
            f"• تمت إضافة: <code>{indexed}</code>",
        ]
        if skipped:
            summary.append(f"• متخطّى (موجود بالفعل): <code>{skipped}</code>")
        if failed_msgs:
            summary.append(f"• فشل: <code>{len(failed_msgs)}</code>")
            summary.extend(failed_msgs[:4])
        summary.append(f"\n📦 إجمالي مكتبتك: <code>{stats['track_count']}</code> تراك.")
        await status_msg.edit_text("\n".join(summary), parse_mode=ParseMode.HTML)

    async def cmd_add(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_message:
            return
        if not context.args:
            await update.effective_message.reply_text(
                "ابعت الأمر بالشكل ده:\n<code>/add رابط_ساوند_كلاود</code>\nأو لبلاي ليست:\n<code>/add رابط_البلاي_ليست 15</code>",
                parse_mode=ParseMode.HTML,
            )
            return
        sc_url = _extract_sc_url(context.args[0])
        if not sc_url:
            await update.effective_message.reply_text("الرابط لازم يكون رابط SoundCloud صحيح.")
            return
        max_tracks = 10
        if len(context.args) >= 2 and context.args[1].isdigit():
            max_tracks = max(1, min(int(context.args[1]), 40))
        await _index_sc_url_with_status(update.effective_message, sc_url, max_tracks=max_tracks)

    async def handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        if not query or not query.data:
            return
        await query.answer()

        if query.data.startswith("mode:"):
            mode = query.data.split(":", 1)[1]
            if mode in MODE_LABELS and query.from_user:
                user_modes[query.from_user.id] = mode
                await query.edit_message_text(
                    f"✅ تم التغيير إلى:\n<b>{_esc(MODE_LABELS[mode])}</b>",
                    parse_mode=ParseMode.HTML,
                )
            return

        if query.data.startswith("idx:") and query.message:
            key = query.data.split(":", 1)[1]
            sc_url = url_store.get(key)
            if not sc_url:
                await query.message.reply_text("انتهت صلاحية الزر، ابعت الرابط مباشرة لإضافته.")
                return
            await _index_sc_url_with_status(query.message, sc_url, max_tracks=1)

    async def handle_audio_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        msg = update.effective_message
        if not msg:
            return

        media = msg.voice or msg.audio or msg.video or msg.video_note or msg.document
        if not media:
            return

        # Filter out non-media documents gracefully
        if msg.document:
            mime = (msg.document.mime_type or "").lower()
            fname = (msg.document.file_name or "").lower()
            allowed_ext = (".mp3", ".wav", ".m4a", ".ogg", ".opus", ".webm", ".flac", ".aac", ".mp4", ".mov", ".mkv")
            if not (mime.startswith("audio/") or mime.startswith("video/") or fname.endswith(allowed_ext)):
                await msg.reply_text("ابعتلي ملف صوت أو فيديو أو ريكورد صوتي عشان أتعرف عليه.")
                return

        file_size = getattr(media, "file_size", 0) or 0
        if file_size > MAX_TG_FILE_BYTES:
            await msg.reply_text("حجم الملف أكبر من 20 ميجا (حد تليجرام للبوتات). ابعت مقطع أقصر (10-15 ثانية كفاية).")
            return

        await context.bot.send_chat_action(chat_id=msg.chat_id, action=ChatAction.TYPING)
        wait_msg = await msg.reply_text("🎧 جاري الاستماع وتحليل المقطع...")

        # Pick appropriate filename extension
        orig_name = getattr(media, "file_name", None) or ""
        if msg.voice:
            ext = ".ogg"
            query_name = orig_name or "voice_note.ogg"
        elif msg.video_note:
            ext = ".mp4"
            query_name = orig_name or "video_note.mp4"
        elif msg.video:
            ext = Path(orig_name).suffix or ".mp4"
            query_name = orig_name or f"video{ext}"
        else:
            ext = Path(orig_name).suffix or ".mp3"
            query_name = orig_name or f"audio{ext}"

        mode = get_mode(update.effective_user.id if update.effective_user else None)

        with tempfile.TemporaryDirectory(prefix="tg_rec_") as tmp:
            tmp_dir = Path(tmp)
            local_path = tmp_dir / f"clip{ext}"
            try:
                tg_file = await context.bot.get_file(media.file_id)
                await tg_file.download_to_drive(custom_path=str(local_path))

                result = await run_hybrid_recognition(
                    db=database,
                    audio_path=local_path,
                    work_dir=tmp_dir,
                    query_name=query_name,
                    mode=mode,
                )
            except AudioDecodeError as exc:
                await wait_msg.edit_text(f"❌ مقدرتش أقرأ الصوت: {_esc(str(exc))}", parse_mode=ParseMode.HTML)
                return
            except Exception as exc:
                logger.exception("Recognition failed")
                await wait_msg.edit_text(f"❌ حصل خطأ أثناء التحليل ({exc.__class__.__name__}). حاول تاني.")
                return

        text, markup, artwork_url = format_recognition_message(result, url_store)
        if artwork_url and result.get("matched"):
            try:
                await msg.reply_photo(
                    photo=artwork_url,
                    caption=text,
                    parse_mode=ParseMode.HTML,
                    reply_markup=markup,
                )
                await wait_msg.delete()
                return
            except Exception:
                # Fall back to clean text edit if Telegram cannot download the artwork URL
                pass

        await wait_msg.edit_text(
            text,
            parse_mode=ParseMode.HTML,
            reply_markup=markup,
            disable_web_page_preview=True,
        )

    async def handle_text_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        msg = update.effective_message
        if not msg or not msg.text:
            return
        sc_url = _extract_sc_url(msg.text)
        if sc_url:
            max_tracks = int(os.getenv("MAX_PLAYLIST_TRACKS", "10"))
            await _index_sc_url_with_status(msg, sc_url, max_tracks=max(1, min(max_tracks, 40)))
            return
        await msg.reply_text(
            "🎙 ابعتلي <b>ريكورد صوتي</b> أو <b>ملف صوت</b> عشان أتعرف عليه، "
            "أو ابعتلي <b>رابط SoundCloud</b> عشان أحفظ بصمته.\n"
            "وللبحث بالاسم اكتب: <code>/find اسم الأغنية</code>",
            parse_mode=ParseMode.HTML,
        )

    app = ApplicationBuilder().token(token.strip()).build()
    app.add_handler(CommandHandler(["start", "help"], cmd_start))
    app.add_handler(CommandHandler("mode", cmd_mode))
    app.add_handler(CommandHandler("stats", cmd_stats))
    app.add_handler(CommandHandler("list", cmd_list))
    app.add_handler(CommandHandler("del", cmd_del))
    app.add_handler(CommandHandler("find", cmd_find))
    app.add_handler(CommandHandler("add", cmd_add))
    app.add_handler(CallbackQueryHandler(handle_callback))
    app.add_handler(
        MessageHandler(
            filters.VOICE | filters.AUDIO | filters.VIDEO | filters.VIDEO_NOTE | filters.Document.ALL,
            handle_audio_message,
        )
    )
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text_message))
    return app


def run_bot_polling() -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise RuntimeError("يرجى تعيين متغير البيئة TELEGRAM_BOT_TOKEN أولاً.")
    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        level=logging.INFO,
    )
    app = build_bot_application(token)
    logger.info("Starting SadaCloud Telegram bot polling...")
    app.run_polling(drop_pending_updates=True)
