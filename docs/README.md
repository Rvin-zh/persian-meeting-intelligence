# مستندات پروژه — دستیار جلسه

## فهرست

سه سند اصلی به **فارسی** (مناسب ارائه/فارغ‌التحصیلی) — هر کدام یک PDF متناظر در `pdf/`:

| فایل | محتوا |
|------|--------|
| [01-project-overview.html](01-project-overview.html) | **شرح پروژه و چشم‌انداز** — مسئله، محصول، معماری، چارچوب AI-native، معیار موفقیت |
| [02-implementation.html](02-implementation.html) | **پیاده‌سازی فنی** — جریان داده، RAG، عامل‌ها، SQLite/Chroma، API، UI، تست‌ها، مدیریت خطا |
| [03-roadmap-and-future-work.html](03-roadmap-and-future-work.html) | **نقشه راه و کارهای آینده** — اسپرینت ۲–۶+، راهنمای برگزارکننده، SOW/قرارداد، sentiment، MLOps، ایده‌های پژوهشی |

منابع تکمیلی:

| فایل | محتوا |
|------|--------|
| [paper/Persian_Meeting_Intelligence_Academic_Paper.pdf](paper/Persian_Meeting_Intelligence_Academic_Paper.pdf) | **گزارش آکادمیک انگلیسی (PDF / [Markdown](paper/Persian_Meeting_Intelligence_Academic_Paper.md))** — گزارش کامل پروژه کارشناسی با بنچمارک بازیابی و تحلیل خطا |
| [../evaluation/eval_meeting_rag.py](../evaluation/eval_meeting_rag.py) | **ارزیابی آفلاین RAG ([نتایج](../evaluation/eval_results.json))** — مقایسه chunking ثابت/هم‌پوشان، FTS5 BM25، TF-IDF و Hybrid RRF روی ۳۰ پرس‌وجوی دوزبانه |
| [PRIVACY_UTILITY_RESEARCH_REPORT.md](PRIVACY_UTILITY_RESEARCH_REPORT.md) | **گزارش پژوهشی حریم خصوصی–کارایی (Research Extension 2026)** — مقایسه `baseline`، `rule_based`، `llm_based` و `hybrid` به همراه نتایج RAGAS و DeepEval |
| [GDPR_TECHNICAL_ASSESSMENT.md](GDPR_TECHNICAL_ASSESSMENT.md) | **ارزیابی فنی مبتنی بر GDPR** — نگاشت مهندسی به اصول مواد ۵، ۱۷، ۲۵، ۳۲ و ۳۵ GDPR |
| [BILINGUAL_MULTIMODAL_BENCHMARK_REPORT.md](BILINGUAL_MULTIMODAL_BENCHMARK_REPORT.md) | **بنچمارک دوزبانه و چندوجهی (متن و صوت FA/EN)** — ارزیابی ۱۰ جلسه متناظر، ۶۰ پرس‌وجو و ۱۰ فایل صوتی ([اسکریپت](../evaluation/eval_bilingual_comparison.py)، [نتایج](../evaluation/bilingual_comparison_results.json)) |
| [../evaluation/eval_privacy_utility.py](../evaluation/eval_privacy_utility.py) | **بنچمارک ۷بعدی حریم خصوصی و بازیابی** — خروجی در `evaluation/privacy_utility_results.json` |
| [../evaluation/eval_ragas_deepeval.py](../evaluation/eval_ragas_deepeval.py) | **ارزیابی RAGAS و DeepEval** — خروجی در `evaluation/ragas_deepeval_results.json` |
| [CHANGELOG.md](CHANGELOG.md) | **تاریخچه تغییرات** — با هر feature به‌روز شود |
| [screenshots/](screenshots/) | **اسکرین‌شات UI/UX** — خانه، جلسه، تسک‌ها، تنظیمات |
| [superpowers/specs/2026-05-26-meeting-assistant-design.md](superpowers/specs/2026-05-26-meeting-assistant-design.md) | Spec طراحی |
| [superpowers/specs/future-sprints-roadmap.md](superpowers/specs/future-sprints-roadmap.md) | نقشه اسپرینت (Markdown) |

## مشاهده HTML

فایل‌های `.html` را در مرورگر باز کنید (RTL، نمودار Mermaid).

## PDF و SVG (خروجی خودکار)

```bash
chmod +x scripts/export-docs.sh
./scripts/export-docs.sh
```

| خروجی | مسیر |
|--------|------|
| **PDF** (فارسی RTL، فونت Vazirmatn) | [docs/pdf/](pdf/) |
| **SVG** (نمودارهای Mermaid) | [docs/diagrams/](diagrams/) |
| **UI screenshots** (Playwright) | [docs/screenshots/](screenshots/) |

برای به‌روزرسانی اسکرین‌شات‌ها (backend + frontend باید روشن باشند):

```bash
chmod +x scripts/capture-ui-screenshots.sh
./scripts/capture-ui-screenshots.sh
```

نیازمندی‌ها: Node.js 20+، اینترنت (اولین بار برای npm و فونت).

## مخزن کد

https://github.com/Rvin-zh/persian-meeting-intelligence
