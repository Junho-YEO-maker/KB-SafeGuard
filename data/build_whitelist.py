import csv
import json
import os
import sys
from urllib.parse import urlparse

sys.path.insert(0, "/workspace/KB")
from train import registrable_domain  # noqa: E402

KB = "/workspace/KB"
MOCK_PATH = os.path.join(KB, "mock_data.json")
FIN_CSV = os.path.join(KB, "data/whitelist/financial_url.csv")
GOV_CSV = os.path.join(KB, "data/whitelist/public_agency_url.csv")


def extract_domain(url: str):
    url = (url or "").strip()
    if not url:
        return None
    if "://" not in url:
        url = "https://" + url
    host = urlparse(url).hostname
    if not host:
        return None
    host = host.lower()
    if host.startswith("www."):
        host = host[4:]
    return registrable_domain(host)


with open(MOCK_PATH, encoding="utf-8") as f:
    mock = json.load(f)

existing = mock["official_domains"]
by_domain = {od["domain"]: od["brand"] for od in existing}
before = len(by_domain)

added_fin = added_gov = skipped = 0

with open(FIN_CSV, encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        raw_url = (row.get("URL") or "").strip()
        brand = (row.get("상호명") or "").strip()
        if raw_url == "URL" or brand == "상호명":  # 소스 CSV에 헤더 행이 여러 번 섞여 들어옴
            skipped += 1
            continue
        dom = extract_domain(raw_url)
        if not dom or not brand:
            skipped += 1
            continue
        if dom not in by_domain:
            by_domain[dom] = brand
            added_fin += 1

with open(GOV_CSV, encoding="cp949", errors="ignore") as f:
    reader = csv.DictReader(f)
    for row in reader:
        dom = extract_domain(row.get("주소"))
        brand = (row.get("사이트명") or "").strip()
        if not dom or not brand:
            skipped += 1
            continue
        if dom not in by_domain:
            by_domain[dom] = brand
            added_gov += 1

merged = [{"domain": d, "brand": b} for d, b in sorted(by_domain.items())]
mock["official_domains"] = merged

with open(MOCK_PATH, "w", encoding="utf-8") as f:
    json.dump(mock, f, ensure_ascii=False, indent=2)
    f.write("\n")

print(f"기존 {before}건 -> 병합 후 {len(merged)}건 (금융 신규 {added_fin} / 공공기관 신규 {added_gov} / 스킵 {skipped})")
