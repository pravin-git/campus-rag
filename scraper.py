"""Scrape PICT placement tables for 2017-18 to 2025-26 into one CSV.

Install:  pip install requests beautifulsoup4 pandas
Run:      python scrape_pict_all_years.py
"""
import re
import time

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE_URL = "https://www.pict.live/placements"
YEARS = [f"{y}-{(y + 1) % 100:02d}" for y in range(2017, 2026)]
LATEST_YEAR = "2025-26"  # the site links this year to the base URL
OUTPUT_FILE = "pict_placements_2017_to_2026.csv"


def fetch_html(year):
    url = BASE_URL if year == LATEST_YEAR else f"{BASE_URL}/{year}"
    headers = {"User-Agent": "Mozilla/5.0 (placement-table-scraper)"}
    response = requests.get(url, headers=headers, timeout=30)
    response.raise_for_status()
    return response.text


def parse_table(html, year):
    soup = BeautifulSoup(html, "html.parser")

    # Guard against being served another year's page under this URL
    heading = soup.find("h1")
    title = heading.get_text("", strip=True) if heading else ""
    if year not in title.replace("\u2013", "-"):
        raise ValueError(f"page heading is '{title}', not {year}")

    for table in soup.find_all("table"):
        headers = [th.get_text(strip=True) for th in table.find_all("th")]
        if "Company" in headers and "LPA" in headers:
            break
    else:
        raise ValueError("company table not found")

    rows = []
    for tr in table.find_all("tr"):
        cells = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
        # Skip the header row and the totals footer (no serial number)
        if len(cells) == len(headers) and cells[0].isdigit():
            rows.append(dict(zip(headers, cells)))
    if not rows:
        raise ValueError("table has no data rows")

    df = pd.DataFrame(rows).drop(columns="#", errors="ignore")

    # A trailing "II" badge marks Group II recruiters
    badge = r"\s*II$"
    df["Group"] = df["Company"].apply(lambda n: "II" if re.search(badge, n) else "I")
    df["Company"] = df["Company"].str.replace(badge, "", regex=True)

    for column in df.columns.drop(["Company", "Group"]):
        df[column] = pd.to_numeric(df[column].str.replace(",", ""), errors="coerce")

    df["Year"] = year
    return df


def main():
    frames, failed = [], []
    for year in YEARS:
        try:
            df = parse_table(fetch_html(year), year)
            frames.append(df)
            print(f"{year}: {len(df)} rows")
        except (requests.RequestException, ValueError) as error:
            failed.append(year)
            print(f"{year}: SKIPPED ({error})")
        time.sleep(2)  # be polite to the server

    if not frames:
        raise SystemExit("Nothing scraped, so no CSV was written.")

    # Columns are matched by name; ones missing in a year are left blank
    combined = pd.concat(frames, ignore_index=True)
    combined["Year"] = combined.pop("Year")  # keep Year as the last column
    combined.convert_dtypes().to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

    print(f"\nSaved {len(combined)} rows to {OUTPUT_FILE}")
    print("Columns:", ", ".join(combined.columns))
    if failed:
        print("MISSING YEARS:", ", ".join(failed))


if __name__ == "__main__":
    main()