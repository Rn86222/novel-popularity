# 小説から surprisal の系列を作る

小説の本文を因果言語モデルに通し、トークンごとの surprisal、すなわち −log P(x_t | x_<t)（nats）を得る。1冊が1本の数値系列になる。この文書は、その手順と、各段の設定を何に基づいて決めたかを書く。測定の多くは 2026年8月に Qwen3-1.7B-Base で行ったもので、詳細はタグ `v0-gutenberg-report` の `docs/FINDINGS.md` にある。

## 流れ

`scripts/compute_surprisal.py` が抽出・前処理・surprisal の計算を順に行い、`scripts/aggregate_units.py` がその結果を文・段落・章ごとにまとめる。Gutenberg では、前処理の前に `scripts/fetch_gutenberg_html.py` で本の HTML を取得しておく。どの段も出力をディスクに残し、済んだ分を飛ばすので、途中で止まっても再開できる。

| 段 | 出力 | 実行ごとのディレクトリを分ける設定 |
|---|---|---|
| 抽出 | `outputs/corpus/<run>/draw.parquet` | コーパス、冊数、seed |
| 前処理 | `outputs/prose/<run>/<id>.json` | コーパス、前処理 |
| surprisal の計算 | `outputs/scores/<run>/surprisal/<id>.npz` | モデルとリビジョン、tokenizer、dtype、窓、前処理 |
| 単位ごとの集計 | `outputs/scores/<run>/units/<id>.parquet` | 集計の規則（`AGGREGATION_VERSION`） |

各ディレクトリの `manifest.json` に設定一式が入る。設定が違う出力は別のディレクトリに入り、混ざらない。

```bash
rye run python scripts/fetch_gutenberg_html.py --n-books 200
rye run python scripts/compute_surprisal.py --corpus gutenberg --model <HF の id> --n-books 200 --prose-only
rye run python scripts/compute_surprisal.py --corpus gutenberg --model <HF の id> --n-books 200
rye run python scripts/aggregate_units.py outputs/scores/<run>
```

`--shard i --n-shards k` で GPU ごとに分担できる。

## コーパス

### Project Gutenberg

どの本を選ぶかは、Hugging Face の `sedthh/gutenberg_english`（リビジョン固定）の目録で決める。LoC 分類 PZ か件名に fiction を含むもので、50,000文字以上の本から一様に抽出する。50,000文字は約8,650語で、短編より少し長い程度である。この下限は根拠をもって決めたものではない。この選び方では雑誌（例: St. Nicholas、36750）や複数作者の短編集も抽出される。

本文は、このデータセットの TEXT 列ではなく、Gutenberg が生成する HTML（`<id>/pg<id>-images.html`）から作る。TEXT 列は、生成コード（Open-Assistant の `project_gutenberg_crawler.ipynb`）を読むと HTML に BeautifulSoup の `get_text()` をかけたもので、段落（`<p>`）と章見出し（`<h2>` など）の区別が失われ、目次・広告・脚注・ページ番号・挿絵の説明文がそのまま残る。抽出した10冊でも、挿絵の説明文（`My Short Story Book with illustration of girl in nightgown carrying candle`）や HTML 版にしかない注記（`Scroll the mouse over the word`）が本文に入っていた。

HTML は Gutenberg の rsync ミラー（`rsync.ibiblio.org::gutenberg-epub`）から取る。Gutenberg の robot policy（https://www.gutenberg.org/policy/robot_access.html）は gutenberg.org への自動アクセスを禁じ、一括取得の方法としてミラー、`/robot/harvest`、オフラインカタログを挙げている。生成ファイルは毎月作り直されるので、取得したファイルの SHA-256 とミラー上の時刻を `data/gutenberg/html/manifest.jsonl` に記録し、ファイル自体を残す。

### 青空文庫

`NOVEL_POPULARITY_DATA_DIR/aozora/` に2つのファイルを置く。

| ファイル | 中身 |
|---|---|
| `cards(青空文庫テキストデータ).zip` | 本文の一括配布。17,156ファイル、Shift_JIS |
| `merged_combined_2022_title.csv` | 目録 `list_person_all_extended`。2022年通年アクセスランキングが結合されており、`popularity/aozora.py` が読む |

NDC の3桁目が3（`x13`、小説・物語）で、20,000文字以上の作品から一様に抽出する。該当は 15,951作品中 1,122作品である。20,000文字という下限は、削除した特徴量が要したトークン数から逆算したもので、今は根拠がない。

## 前処理

前処理の出力は、本文の文字列と、その中の文・段落・章の文字位置（`[start, end)`）である。段落は改行1つでつなぎ、章見出しは本文に入れない（見出しの文字列は章の `title` として残す）。

### Gutenberg: HTML から本文だけを取り出す

`corpus/gutenberg_html.py` が、言語モデルを使わない規則で本文を取り出す。規則を変えたら `EXTRACTION_VERSION` を上げる。規則と、それを決めた根拠は次のとおり。

| 対象 | 扱い | 根拠 |
|---|---|---|
| Gutenberg の冒頭と末尾 | `id="pg-header"`・`id="pg-footer"`・`class="pg-boilerplate"` の要素ごと除く | 生成 HTML はこの要素で囲む。テキスト版の定型文除去ツール（c-w `gutenberg`、gutenbergpy、SPGC、gutenberg-cleaner）はどれも行頭の目印文字列で切るもので、取り過ぎ・取り残しが報告されている（c-w/gutenberg issue #25, #27） |
| ページ番号・挿絵・脚注・転記者注・目次 | クラス名の接頭辞（`pagenum`、`fig`、`illus`、`img`、`caption`、`footnote`、`fnanchor`、`tnote`、`transnote`、`toc`）と、`<table>`・`<img>` で要素ごと除く | Distributed Proofreaders の書式で使われる名前。脚注番号は、`#` へのリンクで中身が `[1]` などのものを除く |
| テキストとして打ち込まれた注 | `[Footnote …]`・`[Illustration …]`・`[Transcriber's note …]`・`[Sidenote …]` を、段落をまたいでも対応する `]` まで除く | Scott（5950）では脚注が本文中に打ち込まれ、詩の引用を含んで段落をまたいでいた。作者自身の角括弧（`[garlic]` など）は残す |
| 本文の範囲 | 最初の章見出しから、最後の章の終わりまで | どの公開コーパス（PG-19、The Pile、Dolma）も前付け・後付けを除いておらず、Chapter Captor（Pethe et al. 2020）は最初の章見出しより前を前付けとしている |
| 章見出し | `CHAPTER IV`・`XII.`・`Story 1—Chapter I.`・`Prologue` などに合う見出し。章見出しか前付け・後付けの見出しが来たら、直前に段落がなくても新しい区切りを始める | 目次の表を除くと、`Contents` と `CHAPTER I` の見出しが段落を挟まずに並び、1つにまとめると第1章が目次ごと捨てられた（10冊中4冊） |
| 本文中の前付け・後付け | `NOTES`・`FOOTNOTES`・`GLOSSARY`・`ADVERTISEMENTS`・`THE END` などの見出しの区切りは除く。最後の章より後は、こうした見出しか、章見出しと同じかより上の段階の見出しが来たところで打ち切る | 10冊では注・用語集・広告・転記者注がこの形だった |
| 最後の章の末尾 | `THE END`・`FINIS` だけの段落、または価格・判型・出版社を含む段落が以降の20%以上かつ3つ以上ある最初の位置で切る | 62229 は最後の章の後に見出しのない出版社の広告が約29,000文字（本の4割）続いていた |
| 文字を含まない段落 | 除く | `* * *` などの場面転換の記号 |
| `<br>` | 改行として残す | 10冊では詩の引用にだけ現れた |

章見出しが1つも見つからない本は、推測せずに除き、理由を `report` に残す。10冊では、見出しが作品名だけの短編集（50613）がこれにあたった。

抽出した10冊（2026年12月12日取得）の結果は次のとおり。どの本も、残った本文の先頭は第1章の書き出し、末尾は最後の章の結びだった（雑誌 36750 を除く）。

| 本 | 章 | 残した割合 | 主に除いたもの |
|---|---|---|---|
| 14882 | 30 | 97% | 目次、献辞、末尾の広告、脚注 |
| 20935 | 31 | 88% | 序文、脚注（13,367文字） |
| 23763 | 25 | 94% | 目次、末尾のシリーズ広告 |
| 24267 | 41 | 99% | `The End.` |
| 32777 | 12 | 99% | ページ番号、目次 |
| 36750 | 10 | 64% | 雑誌。連載小説の章見出しで範囲が決まり、間の記事も残る |
| 50613 | — | — | 章見出しがなく除外 |
| 5950 | 37 | 90% | INTRODUCTION、INTRODUCTORY EPISTLE、NOTES、GLOSSARY、打ち込まれた脚注 |
| 62229 | 14 | 55% | 末尾の広告（29,416文字） |
| 66851 | 26 | 99% | 目次、転記者注 |

### 文の区切り: SaT

段落の中の文の区切りは SaT（`sat-12l-sm`、revision `d70c72a`）で決める。wtpsplit の README のベンチマークで、一般用途の文分割の精度が最も高いモデル（97.4）である。段落の終わりは必ず文の終わりとする。

- 段落を1つずつ SaT に渡すと、短い段落の中の区切りを見逃す（`He said no. She left.` が1文になる）。本の全段落を空白1つでつないで1回で渡し、段落の境界で切り直す。2冊の最初の6章で、文末記号の後に大文字が続く箇所（見逃しの候補）は、段落ごとに渡すと 22件と10件、つないで渡すと 12件と0件だった。残った12件はすべて会話の後の地の文（`"…?" Fred asked`）などで、区切るべきでない箇所だった。
- SaT は既定では入力の改行で必ず区切り、改行の文字を返さない。段落内の改行（詩の行）は同じ長さの空白に置き換えて渡す。
- float16 と float32 で本文はバイト単位で一致した。float16 は GPU で4倍速い。

### 空白を畳む

段落内の連続する空白は1つのスペースに畳む。空白トークンは予測しやすく、その割合は本によって 0.4%〜19% と違った。畳む前は、空白の割合が surprisal（ρ = −0.19）とも人気（ρ = +0.17）とも相関していた。畳むことで、作品間の標準偏差は 3.7% から 1.3% に縮んだ。

### 青空文庫: 記法を除き、行で区切る

ルビ・注記・冒頭の記号説明・底本の情報を除く。外字の記述（`※［＃…］`）は本文の1文字を表すので残し、そのまま surprisal を計算する対象に入る（31%のファイルにあり、1万文字あたり中央値2.65個）。青空文庫は段落の終わりで改行するので、行をそのまま段落とする。

章番号や区切り記号を落とすため、10文字未満で文末記号のない行は捨てる（`MIN_UNIT_CHARS`）。60冊で測ると、文末記号で終わらない行の中央値は14文字、25パーセンタイルは3文字で、捨てられるのは章番号（`一`、`十三`）と区切り記号（`×`）だった。

### 青空文庫の前付けと章

青空文庫の前処理は、今回の見直しの対象に入れていない。青空文庫の30作品では、全作品が1文字目から物語だった。章は空のままである。`strip_markup` が見出しの注記（`［＃「一」は大見出し］` など）を除いてしまうので、章の区切りが失われる。

## surprisal の計算

長い本はモデルの文脈長に収まらないので、4,096トークンの窓を 2,048トークンずつずらして surprisal を計算する。各窓の先頭 2,048トークンは文脈としてだけ使い、surprisal を計算しない。

この値は20冊で文脈の長さを変えて決めた。文脈が短いと、窓の先頭ほど surprisal が高くなる偏りが残る（文脈 256 で −0.15 nats、1,024 で −0.07、2,048 で −0.02）。トークンごとの値は文脈を長くするほど変わり続け、収束しない。測定は Qwen3-1.7B-Base で行ったので、モデルを変えるときは測り直すほうがよい。

## 単位ごとの集計

`surprisal/aggregate.py` が、トークンごとの surprisal を文・段落・章ごとにまとめる。1単位1行の表で、列は次のとおり。

| 列 | 中身 |
|---|---|
| `surprisal_sum` | 単位内のトークンの surprisal の合計（nats）。連鎖律により −log P(単位 ∣ それより前の本文) にあたる（Meister et al. 2021） |
| `n_tokens`・`n_chars`・`n_bytes` | 長さ。`n_chars`・`n_bytes` は区切りを含まない単位の本文のもの |
| `surprisal_per_token`・`surprisal_per_char`・`bits_per_byte` | 合計を長さで割ったもの |
| `blank_surprisal_sum` | 空白だけのトークン（段落末の改行など）の合計 |

- トークンは、その最後の文字が属する単位に入れる。単位は次の単位の始まりまでを持つので、段落末の改行や文の後の空白は前の単位に入る。文字列の確率はその終わりを含む、という議論（Pimentel & Meister 2024）に沿う。区切りのトークンをどちらに入れるかの慣行は文献に見つからなかったので、`blank_surprisal_sum` を引けば区切りを除いた値になるようにしてある。
- tokenizer の offset mapping でトークンの位置を得る。保存したトークン ID を再現できない場合は止まる。2026年12月12日に計算した20冊（mGPT と llm-jp-3-1.8b、各10冊）で、ID はすべて再現され、どの単位にも入らないトークンはなく、単位の合計の和は本全体の合計と 10⁻¹⁰ 以内で一致した。2つの単位にまたがるトークンは、mGPT で 961,428個中2個（`.[`）、llm-jp-3 で0個だった。
- トークンあたりの値は tokenizer によって変わるので、モデルや言語をまたいで比べるには `surprisal_per_char` か `bits_per_byte` を使う（Gao et al. 2020）。長さで割っても長さとの相関は残る（Keller 2004）ので、分析では長さも共変量に入れる必要がある。
- 先頭のトークンは文脈がなく surprisal を持たないので、それを含む単位（各本の最初の文・段落・章）の `surprisal_per_char` と `bits_per_byte` は NaN にする。

## これまでに分かっている系列の性質

- トークン単位の系列はほぼ白色雑音である（121冊で spectral entropy 0.997、lag 1 の自己相関 −0.02）。構造があるとすれば、粗いスケールにしかない。
- 1,000語あたりの改行の数は、前処理を変えても本ごとにばらつく（変動係数 0.36）。改行トークンは予測しやすいので、平均 surprisal を動かす。
- Qwen3-1.7B-Base は、有名な小説も含めて本文をほとんど丸暗記していなかった。確率 0.5 超のトークンが32個以上連続する割合は、平均 0.03% だった。
- 日本語は英語の約3.5倍、1文字あたりのトークン数が多い（Qwen3 の tokenizer で 0.694 と 0.201）。同じトークン数が、2つの言語で違う分量の本文にあたる。

## 計算済みの surprisal

`Qwen/Qwen3-1.7B-Base`（revision `ea980cb`）で Gutenberg 3,541冊の surprisal を計算した結果が、`/data/rn86/novel-popularity/outputs/scores/2026-08-22_qwen3-1.7b-base-ea980cb_w4096-c2048_sentences-sat-12l-sm-d70c72a/` にある。この 3,541冊は Goodreads と照合できた本から選んだもので、現在の抽出とは選び方が違う。今後は使わないが、消さずに残してある。
