"""A synthetic 青空文庫 archive and catalogue for tests."""

import zipfile
from pathlib import Path

import pandas as pd

RULE = "-" * 55
AUTHOR_NAME = "夏目漱石"
BODY = "　吾輩《わがはい》は猫である。名前はまだ無い。\n一\n　どこで生れたか頓と見当がつかぬ。\n"


def make_text(body: str = BODY) -> str:
    notes = f"{RULE}\n【テキスト中に現れる記号について】\n{RULE}"
    return f"題名\n作者\n\n{notes}\n\n{body}\n底本：どこか\n"


def row(
    text_id: int, person: int, role: str, access: float | None, ndc: str = "NDC 913"
) -> dict[str, object]:
    return {
        "作品ID": text_id,
        "分類番号": ndc,
        "作品名": f"作品{text_id}",
        "姓": "夏目" if role == "著者" else "訳者",
        "名": "漱石" if role == "著者" else "某",
        "人物ID": person,
        "役割フラグ": role,
        "初出": "「中央公論」1920（大正9）年4月",
        "公開日": "2001-05-01",
        "アクセス数": access,
    }


def build(
    root: Path,
    works: dict[int, tuple[int, str]],
    ranked: dict[int, float],
    extra: list[dict[str, object]] | None = None,
    ndc: dict[int, str] | None = None,
) -> Path:
    """An archive and a catalogue holding ``works``: id -> (person id, body)."""
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(root / "cards(青空文庫テキストデータ).zip", "w") as bundle:
        for text_id, (person, body) in works.items():
            name = f"cards/{person:06d}/files/{text_id}_ruby_1/{text_id}_ruby_1.txt"
            bundle.writestr(name, make_text(body).encode("shift_jis"))
    rows = [
        row(text_id, person, "著者", ranked.get(text_id), (ndc or {}).get(text_id, "NDC 913"))
        for text_id, (person, _) in works.items()
    ]
    pd.DataFrame(rows + (extra or [])).to_csv(
        root / "merged_combined_2022_title.csv", index=False, encoding="utf-8-sig"
    )
    return root
