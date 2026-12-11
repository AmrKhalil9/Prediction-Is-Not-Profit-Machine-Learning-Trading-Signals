"""One-off: enumerate every *USDT spot symbol ever listed on data.binance.vision
(including delisted ones), by paginating the public S3 bucket listing."""
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET

BUCKET = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
PREFIX = "data/spot/monthly/klines/"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def fetch_page(marker=""):
    url = f"{BUCKET}?delimiter=/&prefix={PREFIX}"
    if marker:
        url += f"&marker={marker}"
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.read()


def main():
    symbols = []
    marker = ""
    while True:
        data = fetch_page(marker)
        root = ET.fromstring(data)
        prefixes = [p.find("s3:Prefix", NS).text for p in root.findall("s3:CommonPrefixes", NS)]
        for p in prefixes:
            sym = p[len(PREFIX):].rstrip("/")
            symbols.append(sym)
        is_truncated = root.find("s3:IsTruncated", NS).text == "true"
        next_marker_el = root.find("s3:NextMarker", NS)
        if not is_truncated or next_marker_el is None:
            break
        marker = next_marker_el.text
        time.sleep(0.05)
    usdt = sorted(s for s in symbols if s.endswith("USDT"))
    for s in usdt:
        print(s)
    print(f"TOTAL_USDT={len(usdt)}", file=sys.stderr)


if __name__ == "__main__":
    main()
