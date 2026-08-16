# novel-popularity

Goodreads の popularity と LLM token surprisal の temporal structure の関係を分析する研究リポジトリ。

**研究方針・仮説・分析設計は [docs/RESEARCH.md](docs/RESEARCH.md) を参照すること。** 本ファイルは開発規約のみを扱う。

## 環境・ツール

- パッケージ管理: **rye**（Python 3.12、`.python-version` で固定）
- Lint / format: **ruff**
- 型検査: **mypy**
- テスト: **pytest**

依存は `rye add` / `rye add --dev` で追加する。`pyproject.toml` を直接編集した場合は `rye sync` でロックファイルを更新し、`requirements.lock` と `requirements-dev.lock` を必ずコミットする。

## コマンド

```bash
rye sync              # 依存のインストール・ロックファイル同期
rye run fmt           # ruff format + import 整理
rye run lint          # ruff check
rye run typecheck     # mypy
rye run test          # pytest
rye run check         # lint + typecheck + test（コミット前に通す）
```

`rye run` を介さず直接実行する場合は `.venv` を有効化すること。システムの `python` / `pip` は使わない。

## ディレクトリ構成

```
src/novel_popularity/   # ライブラリコード（再利用される処理はすべてここ）
tests/                  # pytest
docs/                   # 研究方針・設計判断の記録
data/                   # 入力データ（git 管理外）
outputs/                # 図表・特徴量・分析結果（git 管理外）
notebooks/              # 探索用。確定した処理は src/ に移す
```

`data/` と `outputs/` は `.gitignore` 済み。データセット本体・LLM の重み・生成した surprisal 系列はコミットしない。

## コーディング規約

- 公開関数・メソッドには型注釈を付ける。mypy は strict 設定で通すこと。`type: ignore` は理由をコメントで添える場合のみ許容する。
- 行長・import 順・フォーマットは ruff に従う。手で整形しない。
- notebook に長いロジックを書かない。3回以上使う処理、あるいは分析結果に影響する処理は `src/novel_popularity/` の関数にして、そこに対してテストを書く。
- 数値計算の関数は、既知の入力に対する期待値でテストする（例: 一定系列の burstiness、既知周波数の正弦波の dominant frequency）。実装の内部構造ではなく振る舞いを検証する。

## 再現性

研究コードとして、以下は結果の正しさに直結するため必須とする。

- 乱数を使う処理はすべて seed を引数として受け取り、既定値に依存しない。グローバルな `np.random.seed()` は使わない。
- surprisal を計算した際は、モデル名・リビジョン・tokenizer・context window・chunk size / stride を結果と同じ場所にメタデータとして保存する。これらが違う出力を混ぜて集計しない。
- 分析結果を生成したスクリプトとパラメータが出力から辿れるようにする。
- 外部データの取得はダウンロード処理と前処理を分離し、前処理は生データから決定的に再実行できるようにする。

## 外部 API・大規模計算

- API キーは環境変数から読む。コード・notebook・出力ファイルに書かない。
- LLM 呼び出しやダウンロードには timeout と retry（指数バックオフ）を入れる。数千冊規模のバッチが途中で落ちた際に、完了分をやり直さず再開できる形にする。
- 長時間ジョブは進捗を出力し、中間結果を逐次保存する。

## Git

- Conventional Commits（`feat:` `fix:` `docs:` `test:` `refactor:` `chore:`）を使い、英語で記述する。
- `master` に直接コミットしない。作業ブランチを切る。
- コミット前に `rye run check` を通す。

### マージ方針

`master` は常に `rye sync && rye run check` が通る状態を保つ。これが唯一のマージ条件であり、分析結果が期待通りだったかどうかはマージの可否と無関係。

- マージ条件: `rye run check` が通り、その作業単位が単体で意味をなす状態になっていること。
- 方式: `--no-ff` でマージし、ブランチ単位のまとまりを履歴に残す。squash はしない。どの実験のためにどこまで書いたかが後から追える方が価値が高い。

実験ブランチは長寿命化させない。分析は結論が出るまで時間がかかり、その間に前処理やライブラリ側の変更と乖離するため、以下で分割する。

- **再利用される処理（データ取得・前処理・特徴量計算・I/O）は、実験の結論を待たずに先に `master` へマージする。** ブランチに残すのは実験スクリプト本体だけにする。
- **効果が見つからなかった分析もマージする。** negative result を成果として扱う方針（[docs/RESEARCH.md](docs/RESEARCH.md)）である以上、「効果が無かったので捨てる」とコードごと消え、何を試して何が出なかったかが失われる。結論は結果とともに `docs/` に残す。
