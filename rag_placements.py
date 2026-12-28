"""Ask questions about PICT placements from the terminal (RAG over the master CSV).

Install:  pip install pandas scikit-learn openai
Run:      python rag_placements.py            (add --debug to see retrieved context)
Keep this file in the same folder as the CSV, or edit CSV_FILE.
"""
import re
import sys

import pandas as pd
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# ---------- EDIT THESE ----------
API_KEY = ""
BASE_URL = "https://velona.in/v1"   # OpenAI-compatible URL, often ends in /v1
CHAT_MODEL = "tencent/hy4.1-flash"
CSV_FILE = "pict_placements_2017_to_2026.csv"
# --------------------------------

TOP_K = 8
BRANCHES = ["CE", "E&TC", "IT", "PG"]

SYSTEM_PROMPT = """You answer questions about PICT placement data.
Use only the context. If the answer is not there, say you don't have it.
Prefer the precomputed SUMMARY lines for totals; do not add up rows yourself
when a summary gives the figure. Counts are offers, not necessarily unique
students. State the year, and mention any separate drives included."""


def base_name(company):
    """'Barclays (Compliance)' and 'Siemens 2' become 'Barclays' and 'Siemens'."""
    name = re.sub(r"\s*\(.*?\)", "", company)
    return re.sub(r"\s+\d$", "", name).strip()


def normalise(text):
    return " " + re.sub(r"[^a-z0-9&]+", " ", text.lower()).strip() + " "


def load_data():
    df = pd.read_csv(CSV_FILE)
    for column in BRANCHES + ["M", "F", "Total", "LPA"]:
        if column not in df.columns:
            df[column] = 0
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df["Base"] = df["Company"].map(base_name)
    return df


def totals(rows):
    parts = [f"total offers {rows['Total'].sum():.0f}"]
    parts += [f"{c} {rows[c].sum():.0f}" for c in BRANCHES]
    parts += [f"male {rows['M'].sum():.0f}", f"female {rows['F'].sum():.0f}"]
    return ", ".join(parts)


def drive_text(r):
    return (f"DRIVE {r.Year}: {r.Company} made {r.Total:.0f} offers at {r.LPA} LPA "
            f"(CE {r['CE']:.0f}, E&TC {r['E&TC']:.0f}, IT {r['IT']:.0f}, PG {r['PG']:.0f}, "
            f"male {r.M:.0f}, female {r.F:.0f}).")


def company_summary(rows, company, year):
    drives = "; ".join(f"{r.Company}: {r.Total:.0f} offers at {r.LPA} LPA"
                       for r in rows.itertuples())
    return f"SUMMARY {company} in {year}: {totals(rows)}. Drives: {drives}."


def year_summary(rows, year):
    offered = rows[rows["Total"] > 0]
    average = (offered["LPA"] * offered["Total"]).sum() / offered["Total"].sum()
    per_company = rows.groupby("Base")["Total"].sum().nlargest(10)
    top_hirers = ", ".join(f"{n} {v:.0f}" for n, v in per_company.items())
    best = offered.nlargest(10, "LPA")
    top_paying = ", ".join(f"{r.Company} {r.LPA} LPA" for r in best.itertuples())
    return (f"SUMMARY of year {year}: {totals(rows)}, companies {rows['Base'].nunique()}, "
            f"average package {average:.2f} LPA, highest package with an offer "
            f"{offered['LPA'].max()} LPA. Most offers: {top_hirers}. "
            f"Highest paying: {top_paying}.")


class Retriever:
    def __init__(self, df):
        self.df = df
        self.years = sorted(df["Year"].unique())
        self.companies = sorted(df["Base"].unique(), key=len, reverse=True)
        self.year_docs = {y: year_summary(df[df["Year"] == y], y) for y in self.years}
        self.docs = [drive_text(row) for _, row in df.iterrows()]
        self.docs += list(self.year_docs.values())
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(self.docs)

    def find_years(self, question):
        found = set()
        for start, end in re.findall(r"(20\d\d)(?:\s*[-–/]\s*(\d{4}|\d\d))?", question):
            year = int(start)
            if end:
                found.add(f"{year}-{end[-2:]}")
            else:  # a lone "2025" could mean either academic year
                found.update({f"{year - 1}-{year % 100:02d}", f"{year}-{(year + 1) % 100:02d}"})
        return sorted(found)

    def find_companies(self, question):
        text = normalise(question)
        matches = []
        for name in self.companies:
            if normalise(name) in text:
                matches.append(name)
                text = text.replace(normalise(name), " ")
        if not matches:  # e.g. "TCS" matches "TCS Ninja" and "TCS Digital"
            matches = [n for n in self.companies
                       if len(normalise(n).split()) > 1
                       and f" {normalise(n).split()[0]} " in text
                       and len(normalise(n).split()[0]) > 2]
        return matches

    def retrieve(self, question):
        years = self.find_years(question)
        companies = self.find_companies(question)
        missing = [y for y in years if y not in self.years]
        context = [f"Years available: {', '.join(self.years)}."]
        if missing:
            context.append(f"No data for: {', '.join(missing)}.")
        years = [y for y in years if y in self.years]

        if companies:  # exact lookup
            for company in companies:
                for year in years or self.years:
                    rows = self.df[(self.df["Base"] == company) & (self.df["Year"] == year)]
                    if len(rows):
                        context.append(company_summary(rows, company, year))
                    else:
                        context.append(f"{company} has no entry in {year}.")
        elif years:
            context += [self.year_docs[y] for y in years]
        else:  # general question: every year summary plus similar rows
            context += list(self.year_docs.values())

        if not companies:
            scores = linear_kernel(self.vectorizer.transform([question]), self.matrix)[0]
            for i in scores.argsort()[::-1][:TOP_K]:
                if scores[i] > 0 and self.docs[i] not in context:
                    context.append(self.docs[i])
        return "\n".join(context)


def main():
    debug = "--debug" in sys.argv
    retriever = Retriever(load_data())
    configured = not API_KEY.startswith("YOUR_")
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL) if configured else None
    print("Ask about PICT placements (type 'exit' to quit).")

    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        context = retriever.retrieve(question)
        if debug or client is None:
            print("--- context ---\n" + context + "\n---------------")
        if client is None:
            print("Set API_KEY, BASE_URL and CHAT_MODEL to get answers.")
            continue

        try:
            response = client.chat.completions.create(
                model=CHAT_MODEL,
                temperature=0,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
                ],
            )
            print(response.choices[0].message.content)
        except Exception as error:  # keep the prompt alive on API errors
            print(f"API error: {error}")


if __name__ == "__main__":
    main()