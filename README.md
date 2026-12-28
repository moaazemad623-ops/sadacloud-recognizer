# صدى كلاود — بوت تليجرام + تطبيق ويب للتعرف الصوتي على SoundCloud

أداة عربية بتجمع بين **طريقتين** للتعرف على أي مقطع صوتي وإيجاده على **SoundCloud**:

1. **البصمة الصوتية المحلية (Constellation Audio Fingerprinting)**
   - محرك بصمات مبني بـ `NumPy` + `SciPy` + `SQLite` (زي فكرة Shazam).
   - ممتاز للريمكسات، المهرجانات، السيتات، والتراكات الحصرية الموجودة على SoundCloud فقط.
   - بيحددلك **اسم التراك والرابط والثانية الدقيقة اللي بدأ عندها المقطع**.

2. **ShazamIO + بحث SoundCloud التلقائي**
   - لو المقطع مش موجود في مكتبتك المحلية، النظام بيكمل تلقائياً بـ `shazamio` وبعدها يبحث في SoundCloud عبر `yt-dlp` (`scsearch`) ويرجعلك التراك الأصلي والنتائج القريبة مع زر **«احفظ بصمته محلياً»**.

---

## أولاً: تشغيل بوت تليجرام من الموبايل (الأسهل)

1. افتح تليجرام ودور على **`@BotFather`**.
2. ابعت **`/newbot`** ← اختار اسم للبوت ← اختار يوزرنيم ينتهي بـ `bot`.
3. هيبعتلك **Token** (بالشكل `123456:ABC...`).
4. للتشغيل على استضافة سحابية (**Render** أو **Railway** أو أي سيرفر يدعم Docker):
   - ارفع المشروع على GitHub.
   - أنشئ خدمة جديدة من GitHub باستخدام **`Dockerfile`** (أو `render.yaml` على Render).
   - ضيف متغير البيئة `TELEGRAM_BOT_TOKEN` بقيمة التوكن.
   - السيرفر بيشغل **البوت + واجهة الويب HTTPS مع بعض** تلقائياً عبر `start_all.py`.

### استخدام البوت
- ابعت **ريكورد صوتي (Voice Note)** أو **ملف صوت/فيديو** أو **فيديو دائري** ← هيردلك باسم الأغنية ورابط SoundCloud.
- ابعت **رابط تراك أو بلاي ليست SoundCloud** مباشرة ← هيحفظ بصمته في مكتبتك عشان يتعرف عليه حتى لو حصري!
- الأوامر: `/mode` · `/find اسم الأغنية` · `/stats` · `/list` · `/add رابط [عدد]` · `/del رقم`.

---

## ثانياً: التشغيل المحلي (كمبيوتر / VPS)

```bash
chmod +x run.sh run_bot.sh

# تشغيل تطبيق الويب فقط
./run.sh

# تشغيل بوت التليجرام فقط
export TELEGRAM_BOT_TOKEN="توكن_البوت"
./run_bot.sh

# تشغيل الاتنين مع بعض
export TELEGRAM_BOT_TOKEN="توكن_البوت"
.venv/bin/python start_all.py
```

---

## الهيكل

- `backend/bot.py` — بوت تليجرام بالكامل (`python-telegram-bot`).
- `backend/fingerprint.py` — محرك استخراج ومطابقة البصمات الصوتية.
- `backend/database.py` — قاعدة بيانات SQLite (`data/fingerprints.db`).
- `backend/soundcloud_service.py` — البحث وسحب التراكات والبلاي ليست عبر `yt-dlp`.
- `backend/shazam_service.py` — التعرف عبر `shazamio`.
- `backend/recognizer.py` — المسار المدمج (`hybrid` / `local` / `shazam`).
- `backend/app.py` — سيرفر FastAPI.
- `start_all.py` — يشغل الويب + البوت معاً في عملية واحدة.
- `frontend/` — واجهة عربية RTL.
