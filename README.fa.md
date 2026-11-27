# هوشمندی جلسات فارسی (Persian Meeting Intelligence) — پروژه پایانی کارشناسی

> **استاد راهنما:** [**دکتر روژیار پیرمحمدیانی**](https://research.uok.ac.ir/~rpirmohammadiani/en/)، دانشیار دانشکده مهندسی، دانشگاه کردستان  
> **نویسنده:** آروین ظاهری ([@Rvin-zh](https://github.com/Rvin-zh))  
> **توجه:** این مخزن به دلیل مشکلات حساب قبلی، دوباره بارگذاری شده است.

اپ دمو برای تحلیل جلسات فارسی: **متن یا صوت** → transcript → خلاصه، تسک، RAG، Jira.

[[ English Version ]](README.md) · **[ فارسی ]**

---

**Meetings DB:** SQLite (`data/meetings.db`) — transcripts, summaries, tasks. Legacy JSON in `data/meetings/` migrates on first start.

**Vector DB:** [ChromaDB](https://www.trychroma.com/) (embedded, local — `data/chroma/`).

## پیش‌نیاز

- Python 3.11+
- Node.js 20+
- فایل `.env` در ریشه پروژه (از `.env.example` کپی کنید)

## تست backend

```bash
chmod +x scripts/run-tests.sh
./scripts/run-tests.sh
```

**141 unit tests** (+ **12 live tests** with real APIs) — unit: `./scripts/run-tests.sh` · live: `./scripts/run-live-tests.sh` · both: `./scripts/run-all-tests.sh`

## اجرا

یک ترمینال — backend + frontend:

```bash
chmod +x scripts/run-dev.sh
./scripts/run-dev.sh
```

یا دو ترمینال جدا:

```bash
chmod +x scripts/run-backend.sh
./scripts/run-backend.sh
```

```bash
chmod +x scripts/run-frontend.sh
./scripts/run-frontend.sh
```

باز کنید: http://localhost:4321

## اسناد (سه سند اصلی فارسی)

سه سند اصلی پروژه به فارسی (مناسب ارائه دانشگاهی) در `docs/` — هر کدام یک PDF متناظر در `docs/pdf/`:

- `docs/01-project-overview.html` — **شرح پروژه و چشم‌انداز** (مسئله، محصول، معماری، چارچوب AI-native، معیار موفقیت)
- `docs/02-implementation.html` — **پیاده‌سازی فنی** (جریان داده، RAG، عامل‌ها، API، UI، تست‌ها، مدیریت خطا)
- `docs/03-roadmap-and-future-work.html` — **نقشه راه و کارهای آینده** (اسپرینت ۲–۶+، راهنمای برگزارکننده، هم‌راستایی SOW، sentiment، MLOps، ایده‌های پژوهشی)

سایر منابع:

- `docs/paper/Persian_Meeting_Intelligence_Academic_Paper.pdf` ([Markdown](docs/paper/Persian_Meeting_Intelligence_Academic_Paper.md)) — **گزارش آکادمیک انگلیسی پروژه کارشناسی** (معماری، مرور ادبیات، عامل‌های grounded RAG، بنچمارک آفلاین و تحلیل خطا)
- `evaluation/eval_meeting_rag.py` ([نتایج JSON](evaluation/eval_results.json)) — **اسکریپت ارزیابی آفلاین بازیابی و فیلتر small-talk** روی ۳۰ پرس‌وجوی دوزبانه (`python3 evaluation/eval_meeting_rag.py`)
- `docs/README.md` — فهرست مستندات
- `docs/CHANGELOG.md` — **تاریخچه تغییرات** (با هر feature به‌روز شود)
- Spec: `docs/superpowers/specs/2026-05-26-meeting-assistant-design.md`
- **Voice:** آپلود/ضبط صوت → Gemini رونویسی → همان pipeline تحلیل (`POST /api/transcribe`)
- PDF export: `./scripts/export-docs.sh` → `docs/pdf/` (سه PDF متناظر سه سند بالا)

---

## نویسنده
- **توسعه‌دهنده:** [Rvin-zh](https://github.com/Rvin-zh)
- **مخزن گیت‌هاب:** [https://github.com/Rvin-zh/persian-meeting-intelligence](https://github.com/Rvin-zh/persian-meeting-intelligence)
