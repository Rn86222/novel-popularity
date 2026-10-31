# archive — 使わなくなったコード

分析が済んで使われなくなったコードを、ここに退避してある。

消さずに残す理由は [CLAUDE.md](../CLAUDE.md) の方針にある。この研究の成果の大半は negative result である。「効果が無かったので捨てる」という扱いにすると、コードごと失われ、何を試して何が出なかったかが分からなくなる。ここにあるのは失敗したコードではなく、**答えの出た問い**である。

## この階層の扱い

- **`rye run check` の対象外。** ruff / mypy / pytest はいずれもここを見ない。
- **この場所のままでは動かない。** スクリプトは `novel_popularity.analysis` などを import するが、それらのモジュールもここに退避してあり、インストール済みのパッケージ側には存在しない。
- **出力の場所が変わった。** 2026-08-22 以降、surprisal 系列と特徴量表は実行単位のディレクトリ
  （`outputs/scores/<日付>_<モデル>_<窓>_<前処理>/`）に入る。ここのスクリプトは `surprisal_dir()` を
  引数なしで呼んでいるので、戻すときは `Run` を渡す形に直す必要がある。報告済みの run は
  `outputs/scores/2026-08-18_qwen3-1.7b-base-ea980cb_w4096-c2048_paragraphs/` である。
- **戻し方**: `archive/src/novel_popularity/` 以下のファイルを `src/novel_popularity/` の同じ位置へ、`archive/scripts/` のスクリプトを `scripts/` へ、`archive/tests/` を `tests/` へ移すだけでよい。退避の際に相対 import を絶対 import に書き換えてあるので、ファイルの中身に手を入れる必要はない。
- あるいは、退避前の状態がそのまま動くコミット `844373c` を checkout する。

**[docs/FINDINGS.md](../docs/FINDINGS.md) が `scripts/*.py` として参照しているファイルは、すべてこの `archive/scripts/` にある。** FINDINGS.md は追記のみで過去の記載を書き換えない方針のため、パスは当時のままにしてある。

## スクリプト

### 予測比較 — `run_power.py` に吸収された

`scripts/run_power.py` は観測された上乗せと検出限界の両方を、2つの outcome × 2つのベースラインで出す。以下はその前身で、より狭い問いを立てていた。

| ファイル | 問い | 結果 |
|---|---|---|
| `run_prediction.py` | メタデータの上に surprisal は何か足すか | 足さない。特徴量ブロックの構成コードは `run_power.py::feature_blocks` に逐語的に引き継がれている |
| `run_prediction_floor.py` | 評価数の下限を上げた所で測り直すとどうか | 効果は下限で薄まってはいなかった |
| `run_ratings_floor.py` | 相関は barely-rated な本に乗っているだけではないか | 下限 0/1/2/…/500 の掃き出し。縮小推定の導入で下限という選択自体が不要になった |
| `run_primary_on_rating.py` | 主要5特徴量の族を、評価に対して縮小推定で当てる | 縮小はすべての効果を強めるが、著者内では消え予測にも足さない |

### 位置を保つ表現 — 3通り試して、いずれも人気を予測しない

contour を「手で切った3つの傾き」ではなく関数として扱えば何か出るか、という一連の試み。

| ファイル | 問い | 結果 |
|---|---|---|
| `run_profile.py` | profile をスプライン基底に射影し、係数関数 β(p) を推定する | 仮説の予測する形にならない |
| `run_contour_shape.py` | contour 自体を同様に関数として扱う | 同上 |
| `run_grid_components.py` | scale × position のグリッドを丸ごと入れ、軸をデータに選ばせる | 同上 |

### 図

| ファイル | 用途 |
|---|---|
| `plot_scalograms.py` | 特徴量が1つの数に潰しているグリッドを、最も読まれた本と読まれていない本について描く。**図から目視で仮説を立てる手順は失敗した**という記録 |
| `plot_shape.py` | 効果が直線かどうかをビン平均で確認する。直線だった（負の結果は線形性の産物ではない）。生成元の無い `uid_features.parquet` に依存する |

### 頑健性

| ファイル | 問い | 結果 |
|---|---|---|
| `run_leading_trim.py` | contour 効果は、モデルが暗記した有名な冒頭ではないか | **結論を変えた。** 先頭1%を削ると予測の上乗せがゼロを跨ぐ。同日に出た陽性の撤回根拠 |
| `run_bin_stability.py` | contour はビン数を変えても本の順位を保つか | `contour_argmin` はビン数10%の変更で順位が半分入れ替わる。報告から落とした |
| `run_shuffle_reliability.py` | `*_excess` はテキストを測っているか、シャッフルの乱数を測っているか | 順序依存40個のうち38個が、シャッフルの乱数ではない量を測っている（空行区切りの前処理での測定。文分割に替えた現在は順序依存が42個なので、数え直していない） |
| `run_contour_robustness.py` | contour 効果はジャンル・著者で説明されるか | 説明されない |
| `run_rating_robustness.py` | 平均とばらつきの評価への効果はジャンル・著者・到達で説明されるか | 説明されない |

### 対抗説明

| ファイル | 問い | 結果 |
|---|---|---|
| `run_readability.py` | surprisal は1948年の可読性指標が言う以上のことを言うか | 言う。可読性をベースラインに入れても平均とばらつきの効果は残る |
| `run_leakage.py` | contour 効果は情報構造ではなく再生産量ではないか | infini-gram で Dolma 1.7 への出現回数を引く。**対抗説明を潰す作業として残っているのはこれだけである** |
| `run_chapter_alignment.py` | 章境界で上がるエネルギーは、前処理が消した見出しの跡ではないか | 前処理の産物ではない。ただし物語のまとまりではなくテキストの切れ目の検出 |
| `run_completion.py` | 到達を割った完読率なら予測できるか | できない |

### 測定の妥当性

窓の形状は `surprisal/hf.py` で固定されている。以下はそれを決めた測定で、設計が動かない限り再実行されない。

| ファイル | 問い | 結果 |
|---|---|---|
| `validate_window_geometry.py` | surprisal を求めるトークンに必要な文脈はどれだけか | 文脈 2,048 で残差ドリフト中央値 0.02 nat、ストライド周波数の人工物なし |
| `validate_context_length.py` | 窓 4,096 は測れる構造を決めてしまっていないか | 文脈窓 32,768 で計算し直しても作品間の順位は ρ = 0.96〜0.98 で一致 |

## モジュール

| ファイル | 中身 | 使っていたスクリプト |
|---|---|---|
| `analysis.py` | 相関・偏効果・著者内効果・主成分・ビン形状・下限掃き出し。特徴量を1つずつ検定する枠組み全体。予測比較への移行で報告からは外れた | ほぼ全部 |
| `plotting.py` | 平均 contour、特徴量と人気の散布、ビン平均の形 | `plot_shape.py` |
| `chapters.py` | 章境界の検出と、その周辺のエネルギー | `run_chapter_alignment.py` |
| `leakage.py` | infini-gram API への問い合わせ（timeout・指数バックオフ・行単位の再開つき） | `run_leakage.py` |
| `features/profile.py` | 位置ごとの長距離変動プロファイルとスプライン基底 | `run_profile.py` / `run_contour_shape.py` |
| `features/readability.py` | Flesch、文長、音節数、TTR、hapax、会話率 | `run_readability.py` |
| `features/uid.py` | uniform information density から導いた測度。**リポジトリ内にこれを実行するスクリプトが無く、`outputs/uid_features.parquet` は再生成できない** | なし |
| `goodreads/genres.py` | 棚由来のジャンル比率（件数ではなく比率。件数は outcome を統制することになる） | 統制を使う6本 |
| `goodreads/shelves.py` | 棚の集計と完読率 | `run_completion.py` |

`analysis.py` が持っていた `DEFAULT_CONTROLS` は、報告書のベースラインの定義そのものなので `src/novel_popularity/prediction.py` に移してある。定義が二重にならないよう、ここの `analysis.py` はそちらを import する。

## live 側に残してある依存

以下の4つは `src/` に残してある。live 側のどこからも呼ばれないため未使用に見えるが、
削除すると、下の表のスクリプトを戻したときに import が通らなくなる。**削除しないこと。**

| 関数 | 場所 | 必要とするスクリプト |
|---|---|---|
| `load_contours` | `pipeline.py` | `run_contour_shape.py` |
| `bin_stability` | `features/contour.py` | `run_bin_stability.py` |
| `contour_excess` | `features/contour.py` | `run_leading_trim.py` |
| `reliability` | `shrinkage.py` | `run_primary_on_rating.py` |

## テスト

`archive/tests/` の9ファイルは、上のモジュールに対応する。モジュールを戻すときは一緒に戻す。
