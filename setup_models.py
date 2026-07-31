#!/usr/bin/env python3
"""
setup_models.py — 대용량 모델 파일 다운로드

artifacts/ko_embed.onnx (약 106MB)는 GitHub 100MB 제한을 초과하므로 별도 호스팅한다.
이 스크립트를 한 번 실행하면 필요한 파일을 다운로드한다.

    python setup_models.py

desktop_app.py가 시작 시 자동으로 이 스크립트의 check_and_download()를 호출하므로
보통은 수동 실행할 필요가 없다.

호스팅 위치: GitHub Release의 asset으로 첨부하거나, 별도 URL을 아래에 설정한다.
"""
import os
import sys
import urllib.request
import hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(HERE, "artifacts")

# ── 다운로드 대상 ──
# url이 빈 문자열이면 다운로드를 건너뛴다 (로컬에 이미 있어야 함).
# GitHub Release에 업로드 후 URL을 채운다.
MODELS = [
    {
        "filename": "ko_embed.onnx",
        "url": "",   # ← GitHub Release asset URL을 여기에 넣는다
        "size_mb": 106,
        "description": "한국어 문장 임베딩 모델 (ko-sroberta ONNX int8)",
    },
]


def check_and_download(verbose: bool = True) -> bool:
    """누락된 모델 파일을 다운로드한다. 모두 있으면 True 반환."""
    all_ok = True
    for model in MODELS:
        path = os.path.join(ARTIFACTS_DIR, model["filename"])
        if os.path.exists(path):
            if verbose:
                print(f"  ✓ {model['filename']} (이미 존재)")
            continue

        if not model["url"]:
            if verbose:
                print(
                    f"  ⚠ {model['filename']} 없음 — URL이 설정되지 않았습니다.\n"
                    f"    이 파일 없이도 앱은 동작하지만, 상담 어시스턴트의 임베딩 검색이 비활성화됩니다.\n"
                    f"    파일을 직접 artifacts/ 폴더에 넣거나, setup_models.py의 URL을 설정해주세요."
                )
            all_ok = False
            continue

        if verbose:
            print(f"  ⬇ {model['filename']} 다운로드 중 ({model['size_mb']}MB)...")
        try:
            os.makedirs(ARTIFACTS_DIR, exist_ok=True)
            urllib.request.urlretrieve(model["url"], path, _progress_hook if verbose else None)
            if verbose:
                print(f"  ✓ {model['filename']} 다운로드 완료")
        except Exception as e:
            if verbose:
                print(f"  ✗ {model['filename']} 다운로드 실패: {e}")
            all_ok = False

    return all_ok


def _progress_hook(block_num, block_size, total_size):
    """urllib.request.urlretrieve 진행 콜백."""
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(100, downloaded * 100 // total_size)
        bar = "█" * (pct // 5) + "░" * (20 - pct // 5)
        print(f"\r    [{bar}] {pct}%  ({downloaded // 1024 // 1024}MB / {total_size // 1024 // 1024}MB)", end="", flush=True)
        if downloaded >= total_size:
            print()


if __name__ == "__main__":
    print("KB 세이프가드 — 모델 파일 확인")
    ok = check_and_download(verbose=True)
    if ok:
        print("\n모든 모델 파일이 준비되었습니다. python desktop_app.py 로 실행하세요.")
    else:
        print("\n일부 파일이 누락되었습니다. 위 안내를 확인해주세요.")
    sys.exit(0 if ok else 1)
