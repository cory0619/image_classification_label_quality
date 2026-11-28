"""Roboflow Universe 데이터셋을 ZIP으로 받아 압축을 푼다. 표준 라이브러리만 사용.

사용법:
    $env:ROBOFLOW_API_KEY = "본인_키"
    python scripts/download_roboflow.py https://universe.roboflow.com/<workspace>/<project> [--version N] [--format folder]

API 키는 환경변수 ROBOFLOW_API_KEY 에서만 읽는다.
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

API = "https://api.roboflow.com"
ROOT = Path(__file__).resolve().parent.parent


def api_get(path, key):
    """(status, json) 반환. 키가 들어간 URL은 오류 메시지에 노출하지 않는다."""
    url = f"{API}/{path}?{urllib.parse.urlencode({'api_key': key})}"
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")[:500]
        sys.exit(f"[오류] GET /{path} -> HTTP {e.code}\n{body}")


def parse_target(target):
    parts = [p for p in urllib.parse.urlparse(target).path.split("/") if p] if "://" in target \
        else [p for p in target.split("/") if p]
    if len(parts) < 2:
        sys.exit("[오류] workspace/project 형식의 URL 또는 경로가 필요합니다.")
    version = None
    # .../dataset/3 또는 .../3 형태면 버전으로 사용
    if len(parts) >= 3 and parts[-1].isdigit():
        version = int(parts[-1])
    return parts[0], parts[1], version


def version_numbers(meta):
    nums = []
    for v in meta.get("versions", []):
        m = re.search(r"(\d+)$", str(v.get("id", "")))
        if m:
            nums.append(int(m.group(1)))
    return sorted(nums)


def safe_extract(zip_path, dest):
    dest = dest.resolve()
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if not (dest / name).resolve().is_relative_to(dest):
                sys.exit(f"[오류] ZIP 안에 대상 폴더를 벗어나는 경로가 있습니다: {name}")
        z.extractall(dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target", help="Universe URL 또는 workspace/project[/version]")
    ap.add_argument("--version", type=int, help="버전 번호 (기본: 최신)")
    ap.add_argument("--format", help="내보내기 포맷 (기본: 분류=folder, 그 외=coco)")
    ap.add_argument("--out", help="저장 폴더 (기본: data/<project>/v<N>-<format>)")
    args = ap.parse_args()

    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        sys.exit("[오류] 환경변수 ROBOFLOW_API_KEY 가 설정되어 있지 않습니다.")

    workspace, project, url_version = parse_target(args.target)

    _, meta = api_get(f"{workspace}/{project}", key)
    info = meta.get("project", {})
    ptype = str(info.get("type", "?"))
    print(f"프로젝트 : {info.get('name', project)}")
    print(f"유형     : {ptype}")
    print(f"이미지 수: {info.get('images', '?')}")
    print(f"클래스   : {json.dumps(info.get('classes', {}), ensure_ascii=False)}")
    if info.get("license"):
        print(f"라이선스 : {info['license']}")

    versions = version_numbers(meta)
    print(f"버전     : {versions or '없음'}")
    if not versions:
        sys.exit("[중단] 생성된 버전이 없어 API로는 받을 수 없습니다. "
                 "Roboflow에서 프로젝트를 fork한 뒤 버전을 직접 생성해야 합니다.")

    version = args.version or url_version or versions[-1]
    fmt = args.format or ("folder" if "classification" in ptype else "coco")
    out = Path(args.out) if args.out else ROOT / "data" / project / f"v{version}-{fmt}"
    if out.exists() and any(out.iterdir()):
        sys.exit(f"[중단] 저장 폴더가 비어 있지 않습니다: {out}")
    out.mkdir(parents=True, exist_ok=True)

    print(f"\n버전 {version} 을(를) '{fmt}' 포맷으로 내보내는 중...")
    for _ in range(120):
        status, res = api_get(f"{workspace}/{project}/{version}/{fmt}", key)
        link = (res.get("export") or {}).get("link")
        if status == 200 and link:
            break
        print(f"  생성 중... progress={res.get('progress', '?')}")
        time.sleep(5)
    else:
        sys.exit("[오류] 내보내기가 10분 안에 끝나지 않았습니다. 잠시 후 다시 실행하세요.")

    zip_path = out.parent / f"{project}-v{version}-{fmt}.zip"
    print("ZIP 다운로드 중...")
    with urllib.request.urlopen(link, timeout=120) as r, open(zip_path, "wb") as f:
        total = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            total += len(chunk)
    print(f"  {total / 1e6:.1f} MB 받음")

    safe_extract(zip_path, out)
    zip_path.unlink()

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    n = sum(1 for p in out.rglob("*") if p.suffix.lower() in exts)
    print(f"\n완료: {out}\n이미지 {n}장")
    for d in sorted(p for p in out.iterdir() if p.is_dir()):
        subs = sorted(s.name for s in d.iterdir() if s.is_dir())
        print(f"  {d.name}/ {subs if subs else ''}")


if __name__ == "__main__":
    main()
