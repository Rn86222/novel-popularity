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

#### 分析の対象とする本の条件

次の条件をすべて満たす本を対象とし、その中から一様に抽出する。候補は Hugging Face の `sedthh/gutenberg_english`（リビジョン固定、2023年2月作成）の目録で、Gutenberg の英語の本のうち人の作った HTML 版を持つ 48,284冊である。判定には、人気（Goodreads）と結びつく情報を使わない。人気の高い本ほど判定しやすい情報で選ぶと、選択そのものが結果変数と相関するからである。同じ理由で Wikidata も使わない（Gutenberg の番号を持つ項目は 4,071件しかなく、有名な作品に偏る）。

0. 英語で書かれている。
1. 1つの作品である。1つのファイルに、1つの題名の下の1つの作品だけが入っている。
2. 散文のフィクションである。
3. 作品全体である。
4. 本文（定型文・前付け・後付けを除く）が、指定した文字数以上ある。下限は実行時に指定する。

迷う例は次のように扱う。

| 例 | 扱い | 理由 |
|---|---|---|
| 章のない中編、単独で出た1編の短編 | 入れる（長さは条件4で判定） | 1つの作品 |
| 書簡体・日記体の小説、枠物語 | 入れる | 1つの作品の書き方 |
| 短編集、アンソロジー、雑誌の号、連作短編、「X and Other Stories」 | 入れない | 独立した複数の作品 |
| 作中に詩や歌が挟まる小説 | 入れる | 主体は散文 |
| 韻文の小説、戯曲、詩集 | 入れない | 散文でない |
| 伝記・随筆・歴史・旅行記・知識の本 | 入れない | フィクションでない |
| 翻訳、子ども向けの翻案 | 入れる | それ自体が1つの散文フィクション |
| 未完の作品 | 入れる | 出版された形で全体 |
| 分冊の1巻、章の範囲の抜粋 | 入れない | 一部しかない |
| 分冊が別ファイルの作品 | 今は入れない | 各ファイルは一部。全巻をつなぐ処理は未実装 |

#### 判定の規則と根拠

`corpus/novels.py` が判定する。規則を変えたら `SELECTION_VERSION` を上げる。除外の理由は本ごとにすべて記録され、`corpus.selection()` で一覧できる。

| 条件 | 規則 | 根拠 |
|---|---|---|
| 2 フィクション | 件名に `-- Fiction`・`-- Juvenile fiction` かフィクションの分野名（`Sea stories` など）がある。`-- Authorship`・`-- Biography`・`-- History and criticism` などが付いた件名は数えない | LC の件名標目マニュアル（SHM）H 1790 と H 1095。題名が「: A Novel」の539冊はすべてこの件名を持つ |
| 2 散文 | 件名に `Novels in verse`・`-- Poetry`・`Children's poetry`・`-- Drama` などがあれば除く。ただし `Poetry -- Juvenile fiction` のように同じ件名に `-- Fiction` があるものは、詩を題材にした小説なので数えない。題名の `Poems` も除く | SHM H 1800・H 1780 |
| 1 作品集（目録） | 件名の `Short stories`・`Anthologies`・`Periodicals`、題名の `and Other …`・`Stories`・`Tales`・`Sketches` など、著者 `Various` | LCSH は `Short stories` を作品集に付ける（scope note）。Gutenberg は単独の短編にも付けるが（8冊を確認、918〜6,588語）、50,000文字以上の本で選ばれていたもの20冊のうち16冊は作品集だった。`Fairy tales` は The Water-Babies にも付くので使わない。題名の `;` も使わない（`; Or,` の別題と区別できず、60冊中9冊を誤って除いた） |
| 1 作品集（本文） | 同じ形の章の目印で番号が 1 に戻り、その直前に作品の題名の見出しがある。`Story 2` などの目印がある。異なる作者名の見出しが2つ以上ある | `BOOK II`・`VOL. II`・番号だけの部など、別の形の目印の下での振り直しは1つの長編の部とみなす。題名が「: A Novel」の539冊で反応したのは15冊、「and Other Stories」の368冊では139冊 |
| 3 作品全体 | 題名に `Volume 2`・`Part III`・`Chapters 11 to 15`・`(of 3)` などがあれば除く。`Complete`・`Volumes 1 to 3 (of 3)` は除かない | Gutenberg は巻ごとのファイルと全巻をまとめた Complete の両方を出す（FAQ 2002, V.35）。表記に決まった形はない |
| 4 長さ | 取り出した本文の文字数が下限以上 | 定義どおり |
| 重複 | 副題と版の語を除いた題名と著者が同じものは、本文の最も長い1冊だけ残す | 分析の単位は作品 |

2026年12月13日の目録（48,284冊）では、下限 50,000文字で 12,790冊が選ばれる。規則を決めた後に無作為に選んだ80冊を中身まで読むと、76冊が条件を満たした。誤りは、小説論（`Fiction` だけの件名）、実話の脱出記（`Adventure stories` の件名）、連作短編2冊（構造も件名も長編と区別できない）。除外されたフィクションの件名を持つ本60冊のうち、条件を満たすのに除外されていたのは、`;` の規則を除いた後で2冊（枠物語の `Tales of the Toys`、叢書の巻数を題名に持つ `Le Cocu (… Volume XVIII)`）。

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
| 章の目印 | Chapter Captor（Pethe et al. 2020、`regex_util.py`、MIT）の規則に合わせる。`CHAPTER`・`BOOK`・`PART`・`STORY`・`LETTER`・`VOLUME` などの語の後に、正しい並びのローマ数字、算用数字（3桁まで）、1〜200 の英語の数詞が続く。`THE`・`NO.` を挟んでもよい。見出しタグのほか、クラス名が `chap`・`head` を含む段落と、章番号だけの段落も目印とする。語を伴わない番号は、1 から（第1章に見出しがない場合は 2 から）連続する並びに入るものだけを認める。英語の数詞に題名が続く見出しは認めない | 9,010冊の監査で、`LIL.`・`L. FRANK BAUM`・`1904`・`Seventh Thousand`・`Second Edition` を章とし、`Chapter Thirteen`・`CHAPTER THE SECOND`・`[p9] CHAPTER I`・`<p class="chapter">` を取りこぼしていた |
| 本文の範囲（章のある本） | 番号の並びを始められる最初の章（番号 1・2 か、番号のない Prologue など）から、最後の章の終わりまで。最後の章より後は、前付け・後付けの見出しか作者名の見出し（`By …`）で打ち切る | Chapter Captor は最初の章見出しより前を前付けとする。続編の予告（`Chapter XXXII`）やシリーズの巻数（`Book VI`）から始めない |
| 本文の範囲（章のない本） | 前付け・後付けの見出しで区切られたひと続きの区切りのうち、語数が最も多いもの。その最初の40語以上の段落から始め、その前の短い行は文として終わるもの（会話など）だけ残す | 章のない中編・書簡体小説も条件では対象に入る。題名のページの行は短く、文として終わらない |
| 見出しのまとまり | 章・前付け・後付けの見出しと、本の題名（Gutenberg の冒頭の `pg-title-no-subtitle`）と同じ見出しは、直前に段落がなくても新しい区切りを始める | 目次の表を除くと `Contents` と `CHAPTER I` が並び、第1章が目次ごと捨てられた。Balzac の献辞の見出しが作品の題名の真上にあり、作品ごと献辞として捨てられた |
| 目次・挿絵一覧の見出しの下の文章 | `Contents`・`Illustrations`・`List of …` の区切りは、最初の40語以上の段落の手前で終える | 一覧が表で書かれていると、その下に本文全体が入っていた |
| 飾り文字 | alt が英字1文字の画像の直後の本文が小文字で始まれば、その文字を戻す | 画像を除くと章の最初の1文字が消えていた（`here was once`） |
| 目次へ戻るリンク | 文字列が `Contents` などのリンクは除く。`toc` で始まるクラス名でも、リンク（`<a>`・`<span>`）は除かない | docutils の HTML は章見出しの文字列を `<a class="toc-backref">` で囲む |
| 本文中の前付け・後付け | `NOTES`・`FOOTNOTES`・`GLOSSARY`・`ADVERTISEMENTS`・`THE END` などの見出しの区切りは除く。章の目印を含む区切りは除かない | 章題に目次へのリンクの文字列が入る本がある |
| 最後の章の末尾 | `THE END`・`FINIS` だけの段落、または価格・判型・出版社を含む段落が以降の20%以上かつ3つ以上ある最初の位置で切る | 62229 は最後の章の後に見出しのない出版社の広告が約29,000文字（本の4割）続いていた |
| 文字を含まない段落 | 除く | `* * *` などの場面転換の記号 |
| `<br>` | 改行として残す | 段落内に現れたのは詩の引用だった |

文章のまとまり（40語以上の段落）が1つもない本は、推測せずに除き、理由を `report` に残す。

2026年12月13日に取得した 19,886冊の HTML に当てはめると、19,834冊で本文を取り出せ、52冊は文章のまとまりがなかった。本文が元の文字数の50%未満の本は375冊で、多くは作品集・アンソロジー・作品ガイドだった。選ばれた本から読んだ80冊では、本文の範囲と章の分かれ方はすべて正しかったが、本文の末尾に出版社の広告・目次の残り・印刷所名が1段落残る本が約1割あった。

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

`ai-forever/mGPT` は設定上の文脈長が 2,048 トークンだが、約600トークンを過ぎると surprisal が上がり続け、窓の後半では 6 nats を超える（FINDINGS.md 2026-12-12）。mGPT は窓 512・前半 256 を文脈のみとして使う。`llm-jp/llm-jp-3-1.8b` の文脈長は 4,096 トークンで、上の既定の窓がそのまま収まる。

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
