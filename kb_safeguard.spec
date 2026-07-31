# -*- mode: python ; coding: utf-8 -*-
"""
KB 세이프가드 — PyInstaller 빌드 스펙

이 파일은 PyInstaller가 desktop_app.py를 단일 실행파일(.exe / 바이너리)로
패키징할 때 사용하는 설정이다.

빌드 (Windows에서):
    pip install -r requirements-desktop.txt pyinstaller
    pyinstaller kb_safeguard.spec

빌드 (GitHub Actions):
    .github/workflows/build-desktop.yml 이 자동으로 실행한다.

산출물:
    dist/KB세이프가드.exe   (Windows)
    dist/KB세이프가드       (macOS / Linux)
"""

import os
import sys

block_cipher = None
HERE = os.path.abspath(os.path.dirname(SPECPATH))

# ── 번들에 포함할 데이터 파일 ──
# (소스 경로, 번들 내 목적 경로)
datas = [
    (os.path.join(HERE, 'templates'), 'templates'),
    (os.path.join(HERE, 'static'), 'static'),
    (os.path.join(HERE, 'mock_data.json'), '.'),
    (os.path.join(HERE, 'kb_regulations.json'), '.'),
    # artifacts/ 전체 (모델 파일들)
    (os.path.join(HERE, 'artifacts'), 'artifacts'),
]

# .env.example은 포함하되 .env(API 키)는 절대 포함하지 않는다
if os.path.exists(os.path.join(HERE, '.env.example')):
    datas.append((os.path.join(HERE, '.env.example'), '.'))

# ── 숨겨진 import (PyInstaller 자동 감지 실패 대비) ──
hiddenimports = [
    'flask',
    'jinja2',
    'werkzeug',
    'onnxruntime',
    'lightgbm',
    'sklearn',
    'sklearn.ensemble',
    'sklearn.tree',
    'sklearn.utils',
    'numpy',
    'joblib',
    'webview',
    # complaint_advisor가 사용하는 모듈들
    'json',
    'math',
    're',
    'collections',
    'datetime',
]

a = Analysis(
    ['desktop_app.py'],
    pathex=[HERE],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # 학습 전용 — 배포에 불필요한 대형 패키지 제외
        'torch', 'torchvision', 'torchaudio',
        'transformers', 'tokenizers',
        'matplotlib', 'pandas',
        'IPython', 'notebook', 'jupyter',
        'PIL', 'cv2',
        'pytest',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='KB세이프가드',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,              # UPX 압축 (설치되어 있으면)
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,          # 콘솔 창 숨김 (GUI 앱이므로)
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,              # TODO: 앱 아이콘 추가 시 여기에 .ico 경로
)
