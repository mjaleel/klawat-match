"""
مطابقة الدور الثاني - إيجاد الأسماء غير المطابقة في قاعدة بيانات الموظفين
تشغيل: streamlit run match_round2.py

هذا الإصدار يسمح باختيار الأعمدة ديناميكيًا من الملفين (بدل الأسماء الثابتة في الكود)،
مع جعل مطابقة المدرسة/القسم اختيارية، وإمكانية اختيار أي أعمدة إضافية من قاعدة
البيانات تريد جلبها إلى ملف النتائج.
"""

import re
import itertools
from collections import defaultdict

import pandas as pd
import streamlit as st
from rapidfuzz import fuzz

st.set_page_config(page_title="مطابقة الدور الثاني", layout="wide")

# ----------------------------- إعدادات قابلة للتعديل -----------------------------
# هذه القيم تُستخدم فقط كتخمين افتراضي عند اختيار الأعمدة (إن وُجد عمود بنفس الاسم
# يُختار تلقائيًا)، ويمكن للمستخدم تغييرها من الواجهة دون أي تعديل على الكود.
DEFAULT_COL_ORIG_NAME = "الاسم الأصلي"
DEFAULT_COL_NAME_NOTE = "ملاحظة الاسم"
DEFAULT_COL_ORIG_SCHOOL = "أسم المدرسة  (الأصلي)"
DEFAULT_NOMATCH_MARK = "لم يتم العثور"

DEFAULT_DB_COL_NAME = "الاسم"
DEFAULT_DB_COL_SCHOOL = "القسم"

# حدود الثقة - عدّلها إذا أردت مطابقات أكثر/أقل صرامة
WORDALIGN_MIN_AVG = 75
CONFIRM_MINWORD_HIGH = 88
CONFIRM_SCHOOL_LOW_OK = 50
CONFIRM_MINWORD_MED = 80
CONFIRM_SCHOOL_MED_OK = 65
EXACT3_MULTI_SCHOOL_OK = 65
CONFIRM_MINWORD_NOSCHOOL = 92  # يُستخدم فقط عند عدم توفر عمود مدرسة في الملفين
# -----------------------------------------------------------------------------


def normalize(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        return ""
    s = name.strip()
    s = re.sub(r"[\u064B-\u0652]", "", s)  # تشكيل
    s = s.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ٱ", "ا")
    s = s.replace("ة", "ه").replace("ى", "ي")
    s = re.sub(r"\s+", " ", s).strip()
    return s


COMPOUND_PREFIXES = {"عبد", "ابو", "ابا", "ام", "ابي"}


def merge_compound(words: list) -> list:
    """يدمج الكلمات المركبة المكتوبة بمسافة مثل 'عبد الله' -> 'عبدالله'
    حتى تتطابق مع نفس الاسم المكتوب بدون مسافة في المصدر الآخر."""
    merged = []
    i = 0
    while i < len(words):
        w = words[i]
        if w in COMPOUND_PREFIXES and i + 1 < len(words):
            merged.append(w + words[i + 1])
            i += 2
        else:
            merged.append(w)
            i += 1
    return merged


def normalize_school(s: str) -> str:
    if not isinstance(s, str) or not s.strip():
        return ""
    s = s.strip()
    s = re.sub(
        r"^(ش[./]|ث\.|ابتدائيه|ابتدائية|متوسطه|متوسطة|ثانويه|ثانوية|مدرسه|مدرسة)\s*",
        "",
        s,
    )
    return normalize(s)


def guess_index(columns, *candidates) -> int:
    """يخمّن فهرس العمود الافتراضي داخل قائمة أعمدة عادية (بدون خيار "بدون")."""
    cols = list(columns)
    for cand in candidates:
        if cand in cols:
            return cols.index(cand)
    return 0


def guess_index_with_none(columns, *candidates) -> int:
    """نفس الفكرة، لكن للقوائم التي يكون أول عنصر فيها خيار "بدون" (index=0)."""
    cols = list(columns)
    for cand in candidates:
        if cand in cols:
            return cols.index(cand) + 1
    return 0


@st.cache_data(show_spinner="جاري تجهيز فهرس قاعدة البيانات...")
def build_db_index(df2_raw: pd.DataFrame, name_col: str, school_col):
    """يبني فهارس سريعة على قاعدة البيانات مرة واحدة فقط (يُخزَّن مؤقتاً حسب
    الملف والأعمدة المختارة)."""
    df2 = df2_raw.copy()
    df2["norm_name"] = df2[name_col].apply(normalize)
    df2["words"] = df2["norm_name"].apply(lambda x: merge_compound(x.split()))
    df2["norm3"] = df2["words"].apply(lambda w: " ".join(w[:3]))
    df2["norm_school"] = df2[school_col].apply(normalize_school) if school_col else ""

    by3 = defaultdict(list)          # أول 3 كلمات -> صفوف
    by_prefix = defaultdict(set)     # أول حرفين من أي كلمة -> صفوف (للترشيح السريع)
    for i, row in df2.iterrows():
        by3[row["norm3"]].append(i)
        for w in row["words"][:4]:
            if len(w) >= 2:
                by_prefix[w[:2]].add(i)

    return df2, by3, by_prefix


def word_align_score(orig_words, cand_words):
    n = len(orig_words)
    cand_sub = cand_words[: max(n, 4)]
    best = None
    k = min(n, len(cand_sub))
    if k == 0:
        return 0, [0] * n
    for perm in itertools.permutations(range(len(cand_sub)), k):
        scores = [fuzz.ratio(orig_words[oi], cand_sub[ci]) for oi, ci in enumerate(perm)]
        avg = sum(scores) / n
        if best is None or avg > best[0]:
            best = (avg, scores)
    return best


def match_one(orig_name, orig_school, df2, by3, by_prefix, name_col, school_col, fetch_cols, use_school):
    n_orig = normalize(orig_name)
    words = merge_compound(n_orig.split())
    if not words:
        return None
    orig3 = words[:3]
    key3 = " ".join(orig3)
    n_orig_school = normalize_school(orig_school) if use_school else ""

    candidate_idx = by3.get(key3, [])
    match_type, best_row, min_word, school_score, review_note = None, None, 100, 0, ""

    if candidate_idx:
        cands = df2.loc[candidate_idx].copy()
        if use_school:
            cands["school_score"] = cands["norm_school"].apply(
                lambda s: fuzz.token_sort_ratio(n_orig_school, s)
            )
            cands = cands.sort_values("school_score", ascending=False)
        best_row = cands.iloc[0]
        school_score = best_row["school_score"] if use_school else 0
        match_type = "exact3" if len(candidate_idx) == 1 else f"exact3_multi({len(candidate_idx)})"

        if len(candidate_idx) > 1:
            if use_school:
                alts = [
                    f"({r[school_col]} - تطابق مدرسة {r['school_score']:.0f}%)"
                    for _, r in cands.iterrows()
                ]
                review_note = (
                    f"يوجد {len(candidate_idx)} أشخاص بنفس الاسم الثلاثي في القاعدة، "
                    f"تم اختيار الأقرب بالمدرسة. كل المرشحين: " + " | ".join(alts)
                )
            else:
                review_note = (
                    f"يوجد {len(candidate_idx)} أشخاص بنفس الاسم الثلاثي في القاعدة، ولا يوجد عمود "
                    f"مدرسة مُفعّل للتفريق بينهم - يُرجى المراجعة اليدوية."
                )
    else:
        prefixes = {w[:2] for w in orig3 if len(w) >= 2}
        shortlist = set()
        for p in prefixes:
            shortlist |= by_prefix.get(p, set())

        best_avg, best_cand, best_scores = 0, None, None
        for i in shortlist:
            cwords = df2.at[i, "words"]
            if len(cwords) < 2:
                continue
            avg, scores = word_align_score(orig3, cwords)
            if avg > best_avg:
                best_avg, best_cand, best_scores = avg, df2.loc[i], scores

        if best_cand is not None and best_avg >= WORDALIGN_MIN_AVG:
            best_row = best_cand
            min_word = min(best_scores)
            school_score = (
                fuzz.token_sort_ratio(n_orig_school, best_cand["norm_school"]) if use_school else 0
            )
            match_type = "wordalign"
            review_note = (
                f"لا يوجد تطابق تام للاسم الثلاثي بالحروف؛ الاسم الأقرب وُجد عبر تشابه "
                f"الكلمات (أضعف كلمة تطابقت بنسبة {min_word:.0f}%) - تحقّق من الإملاء يدويًا."
            )

    if best_row is None:
        result = {"الاسم الأصلي": orig_name}
        if use_school:
            result["المدرسة الأصلية"] = orig_school
        result["الاسم المقترح"] = None
        if use_school:
            result["المدرسة المقترحة"] = None
        for c in fetch_cols:
            result[c] = None
        result["النسبة الإجمالية للتطابق"] = 0
        result["نسبة تطابق الكلمات"] = 0
        if use_school:
            result["نسبة تطابق المدرسة"] = 0
        result["طريقة المطابقة"] = "-"
        result["الحالة"] = "❌ لم يوجد مرشح"
        result["ملاحظات التدقيق"] = "لا يوجد أي مرشح مناسب في القاعدة لهذا الاسم."
        return result

    if match_type == "exact3":
        confidence = "✅ مؤكد"
    elif match_type.startswith("exact3_multi"):
        if use_school:
            confidence = "✅ مؤكد" if school_score >= EXACT3_MULTI_SCHOOL_OK else "⚠️ يحتاج مراجعة يدوية"
        else:
            confidence = "⚠️ يحتاج مراجعة يدوية"
        min_word = 100
    else:  # wordalign
        if use_school:
            if min_word >= CONFIRM_MINWORD_HIGH and school_score >= CONFIRM_SCHOOL_LOW_OK:
                confidence = "✅ مؤكد"
            elif min_word >= CONFIRM_MINWORD_MED and school_score >= CONFIRM_SCHOOL_MED_OK:
                confidence = "✅ مؤكد"
            else:
                confidence = "⚠️ يحتاج مراجعة يدوية"
        else:
            confidence = "✅ مؤكد" if min_word >= CONFIRM_MINWORD_NOSCHOOL else "⚠️ يحتاج مراجعة يدوية"

    overall_pct = round(0.65 * min_word + 0.35 * school_score, 1) if use_school else round(min_word, 1)

    if confidence == "⚠️ يحتاج مراجعة يدوية" and not review_note:
        review_note = "نسبة التطابق أقل من الحد الأدنى المعتمد للتأكيد التلقائي - يُرجى التحقق يدويًا."

    result = {"الاسم الأصلي": orig_name}
    if use_school:
        result["المدرسة الأصلية"] = orig_school
    result["الاسم المقترح"] = best_row[name_col]
    if use_school:
        result["المدرسة المقترحة"] = best_row[school_col]
    for c in fetch_cols:
        result[c] = best_row[c]
    result["النسبة الإجمالية للتطابق"] = overall_pct
    result["نسبة تطابق الكلمات"] = round(min_word, 1)
    if use_school:
        result["نسبة تطابق المدرسة"] = round(school_score, 1)
    result["طريقة المطابقة"] = match_type
    result["الحالة"] = confidence
    result["ملاحظات التدقيق"] = review_note
    return result


def style_status(val):
    if "مؤكد" in str(val) and "يحتاج" not in str(val):
        return "background-color: #E2EFDA"
    if "يحتاج" in str(val):
        return "background-color: #FFF2CC"
    if "لم يوجد" in str(val):
        return "background-color: #FCE4E4"
    return ""


# --------------------------------- واجهة المستخدم ---------------------------------
st.title("🔎 مطابقة الدور الثاني - الأسماء غير المطابقة")
st.caption("يطابق الأسماء التي لم تُطابق في الدور الأول مع قاعدة بيانات الموظفين، مع تأكيد اختياري عبر المدرسة/القسم.")

col1, col2 = st.columns(2)
with col1:
    f1 = st.file_uploader("📄 ملف نتائج المطابقة (الدور الأول)", type=["xlsx"])
with col2:
    f2 = st.file_uploader("📄 ملف قاعدة البيانات", type=["xlsx"])

if f1 and f2:
    df1 = pd.read_excel(f1)
    df2_raw = pd.read_excel(f2)

    st.subheader("🔧 اختيار الأعمدة")
    st.caption("اختر الأعمدة المطلوبة من كل ملف. عمود المدرسة/القسم اختياري في كلا الملفين.")

    sel1, sel2 = st.columns(2)

    with sel1:
        st.markdown("**ملف نتائج المطابقة (الدور الأول)**")
        col_orig_name = st.selectbox(
            "عمود الاسم الأصلي", df1.columns,
            index=guess_index(df1.columns, DEFAULT_COL_ORIG_NAME), key="col_orig_name",
        )

        filter_unmatched = st.checkbox("تصفية الصفوف غير المطابقة فقط", value=True, key="filter_unmatched")
        col_name_note, nomatch_mark = None, None
        if filter_unmatched:
            col_name_note = st.selectbox(
                "عمود حالة/ملاحظة المطابقة", df1.columns,
                index=guess_index(df1.columns, DEFAULT_COL_NAME_NOTE), key="col_name_note",
            )
            nomatch_mark = st.text_input(
                "النص الدال على عدم المطابقة", value=DEFAULT_NOMATCH_MARK, key="nomatch_mark",
            )

        school_opts_1 = ["-- بدون مطابقة مدرسة --"] + list(df1.columns)
        col_orig_school_sel = st.selectbox(
            "عمود المدرسة الأصلية (اختياري)", school_opts_1,
            index=guess_index_with_none(df1.columns, DEFAULT_COL_ORIG_SCHOOL), key="col_orig_school",
        )
        col_orig_school = None if col_orig_school_sel == school_opts_1[0] else col_orig_school_sel

    with sel2:
        st.markdown("**ملف قاعدة البيانات**")
        db_col_name = st.selectbox(
            "عمود الاسم في القاعدة", df2_raw.columns,
            index=guess_index(df2_raw.columns, DEFAULT_DB_COL_NAME), key="db_col_name",
        )

        school_opts_2 = ["-- بدون مطابقة مدرسة --"] + list(df2_raw.columns)
        db_col_school_sel = st.selectbox(
            "عمود المدرسة/القسم في القاعدة (اختياري)", school_opts_2,
            index=guess_index_with_none(df2_raw.columns, DEFAULT_DB_COL_SCHOOL), key="db_col_school",
        )
        db_col_school = None if db_col_school_sel == school_opts_2[0] else db_col_school_sel

        remaining_cols = [c for c in df2_raw.columns if c not in {db_col_name, db_col_school}]
        db_fetch_cols = st.multiselect(
            "أعمدة إضافية تريد جلبها من القاعدة إلى النتائج (مثل Iban، القسم الرئيسي)",
            remaining_cols, default=remaining_cols, key="db_fetch_cols",
        )

    if col_orig_school and col_orig_school == col_orig_name:
        st.warning("اخترت نفس العمود للاسم والمدرسة في ملف النتائج - تأكد من ذلك.")
    if db_col_school and db_col_school == db_col_name:
        st.warning("اخترت نفس العمود للاسم والمدرسة في قاعدة البيانات - تأكد من ذلك.")

    use_school = bool(col_orig_school) and bool(db_col_school)
    if bool(col_orig_school) != bool(db_col_school):
        st.warning(
            "لتفعيل تأكيد المطابقة عبر المدرسة، اختر عمود المدرسة في كلا الملفين. "
            "سيتم الاعتماد على الاسم فقط حتى يتم ذلك."
        )

    if filter_unmatched:
        nomatch = df1[df1[col_name_note].astype(str).str.contains(nomatch_mark, na=False)]
    else:
        nomatch = df1

    st.info(f"عدد الأسماء المراد مطابقتها: **{len(nomatch)}**")

    if st.button("🚀 ابدأ المطابقة", type="primary"):
        df2, by3, by_prefix = build_db_index(df2_raw, db_col_name, db_col_school)

        progress = st.progress(0, text="جاري المطابقة...")
        rows = []
        total = len(nomatch)
        for n, (_, r) in enumerate(nomatch.iterrows(), start=1):
            orig_school_val = r[col_orig_school] if use_school else None
            rows.append(
                match_one(
                    r[col_orig_name], orig_school_val, df2, by3, by_prefix,
                    db_col_name, db_col_school, db_fetch_cols, use_school,
                )
            )
            if n % max(1, total // 50) == 0 or n == total:
                progress.progress(n / total, text=f"جاري المطابقة... {n}/{total}")
        progress.empty()

        result_df = pd.DataFrame(rows)
        st.session_state["result_df"] = result_df

    if "result_df" in st.session_state:
        result_df = st.session_state["result_df"]

        n_confirmed = (result_df["الحالة"] == "✅ مؤكد").sum()
        n_review = (result_df["الحالة"] == "⚠️ يحتاج مراجعة يدوية").sum()
        n_none = (result_df["الحالة"] == "❌ لم يوجد مرشح").sum()

        c1, c2, c3 = st.columns(3)
        c1.metric("✅ مؤكدة", n_confirmed)
        c2.metric("⚠️ تحتاج مراجعة", n_review)
        c3.metric("❌ بلا مرشح", n_none)

        filter_choice = st.radio(
            "عرض:", ["الكل", "✅ مؤكد", "⚠️ يحتاج مراجعة يدوية", "❌ لم يوجد مرشح"], horizontal=True
        )
        shown = result_df if filter_choice == "الكل" else result_df[result_df["الحالة"] == filter_choice]

        st.dataframe(
            shown.style.map(style_status, subset=["الحالة"]),
            use_container_width=True,
            height=500,
        )

        # تنزيل النتائج كـ Excel بتنسيق منظم
        import io
        from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        from openpyxl.utils import get_column_letter

        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            result_df.to_excel(writer, index=False, sheet_name="نتائج الدور الثاني")

        buffer.seek(0)
        wb_bytes = buffer
        from openpyxl import load_workbook

        wb = load_workbook(wb_bytes)
        ws = wb.active
        ws.sheet_view.rightToLeft = True

        header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
        header_font = Font(bold=True, color="FFFFFF", size=12)
        center = Alignment(horizontal="center", vertical="center", wrap_text=True)
        thin = Side(style="thin", color="B7B7B7")
        border = Border(left=thin, right=thin, top=thin, bottom=thin)
        fills = {
            "✅ مؤكد": PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid"),
            "⚠️ يحتاج مراجعة يدوية": PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid"),
            "❌ لم يوجد مرشح": PatternFill(start_color="FCE4E4", end_color="FCE4E4", fill_type="solid"),
        }

        for cell in ws[1]:
            cell.fill, cell.font, cell.alignment, cell.border = header_fill, header_font, center, border
        ws.row_dimensions[1].height = 28

        status_col = next(j for j, c in enumerate(ws[1], 1) if c.value == "الحالة")
        for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
            fill = fills.get(row[status_col - 1].value)
            for cell in row:
                cell.alignment = Alignment(horizontal="right", vertical="center", wrap_text=True)
                cell.border = border
                if fill:
                    cell.fill = fill
            ws.row_dimensions[row[0].row].height = 20

        for col_cells in ws.columns:
            max_len = max((len(str(c.value)) for c in col_cells if c.value), default=0)
            ws.column_dimensions[get_column_letter(col_cells[0].column)].width = min(max(max_len + 4, 14), 45)

        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions

        out_buffer = io.BytesIO()
        wb.save(out_buffer)
        out_buffer.seek(0)

        st.download_button(
            "⬇️ تنزيل النتائج (Excel منسّق)",
            data=out_buffer,
            file_name="نتائج_مطابقة_الدور_الثاني.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
else:
    st.warning("ارفع ملف نتائج المطابقة وملف قاعدة البيانات للبدء.")
