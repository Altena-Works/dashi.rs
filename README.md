<h1 align="center">dashi.rs</h1>

<p align="center">
  <strong>v1.1.0 · Pure Rust · Zero Dependencies · Apache-2.0</strong>
</p>

<p align="center">
  <a href="https://huggingface.co/4ltena/combu-v2-1.32M"><strong>Combu v2 (HuggingFace)</strong></a> · <a href="#はじめ方">はじめ方</a> · <a href="#主な機能">主な機能</a> · <a href="#ベンチマーク純-cpuアイドル実測">ベンチマーク</a> · <a href="#モジュール構成">モジュール構成</a>
</p>

**dashi.rs** は、日本語かな漢字変換（IME）向け超軽量ニューラルリランカー [**Combu**](https://huggingface.co/4ltena/combu-v2-1.32M) のために設計した、外部クレート依存ゼロの Pure-Rust CPU 推論エンジンです。`Q8_0` 量子化 GGUF モデルを直接読み込み、Prefix-Trie による共有 KV 計算と SIMD 最適化 GEMM により、純 CPU で **1 ミリ秒未満（`0.95 ms`）** の候補再ランキングを行います。

- **提供範囲**：Rust ライブラリ（`dashi` クレート）および実入力ベンチマーク用 CLI（`real_bench_dashi` / `bench_dashi`）を提供しています。`Cargo.toml` の `[dependencies]` は空であり、Rust 標準ライブラリ（`std`）のみでビルドできます。
- **対応モデル**：[**`4ltena/combu-v2-1.32M`**](https://huggingface.co/4ltena/combu-v2-1.32M)（`1.29M` パラメータ・`1.62 MB` `Q8_0` GGUF・外部 n-gram テーブル不要）のバックボーン推論にネイティブ対応しています。
- **状態の表記**：本 README の「主な機能」では、印のない項目を現行コードで動作する実装済み機能、**［計画］**を未着手の予定項目として区別しています。

---

## はじめ方

> [!NOTE]
> `dashi.rs` はトークン ID 列（`&[usize]`）を受け取る推論エンジンです。テキストのトークン化（`kototok-ime-8k` 等）と辞書ラティス候補生成（Mozc 等）はホスト IME 側で行います。学習済み重み（`combu-v2-1.32M-Q8_0.gguf`）と `tokenizer.json` は [**`4ltena/combu-v2-1.32M`**](https://huggingface.co/4ltena/combu-v2-1.32M) から取得できます。

### 1. ライブラリとして組み込む

`Cargo.toml` にリポジトリを追加します。

```toml
[dependencies]
dashi = { git = "https://github.com/Altena-Works/dashi.rs" }
```

`DashiModel`・`SpinPool`・`KvCache`・`BatchScratch` は呼び出し間で再利用できます。共有プレフィックスと候補トークン列を渡すと、1 パスの Prefix-Trie 走査で各候補の対数確率を返します。

```rust
use dashi::{BatchScratch, DashiModel, KvCache, ScoreOptions, SpinPool};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = DashiModel::load_gguf("combu-v2-1.32M-Q8_0.gguf")?;
    let pool = SpinPool::new(4);
    let mut kv = KvCache::new(&model.meta);
    let mut scratch = BatchScratch::new(&model.meta, 64);

    // 例: [BOS] + 左文脈トークンID列（左文脈なしの場合は [8698] のみ）
    let prefix = vec![8698usize];
    // 例: 辞書ラティスから得た候補ごとのトークンID列（末尾に EOS=8700）
    let candidates = vec![
        vec![1234, 5678, 8700],
        vec![1234, 5690, 8700],
    ];

    let opts = ScoreOptions {
        skip_root_lse: true, // 候補順位を完全に保ったままルート LSE を省略
        ..ScoreOptions::default()
    };
    let (details, _loops) = model.score_candidates_detailed_with_opts(
        &pool,
        &prefix,
        &candidates,
        &mut kv,
        &mut scratch,
        opts,
    );

    for (idx, d) in details.iter().enumerate() {
        println!("cand[{idx}] total_lp={:.4} surf_sum={:.4} eos_lp={:.4}", d.total_lp, d.surf_sum, d.eos_lp);
    }
    Ok(())
}
```

### 2. ベンチマーク CLI をビルドして実行する

```sh
cargo build --release

# 固定長マイクロベンチマーク（Lp=18, K=3x4）
target/release/bench_dashi combu-v2-1.32M-Q8_0.gguf

# 実入力 TSV に対するベンチマーク（4スレッド、各入力5回反復の中央値、ゼロ損失ルート正規化省略）
target/release/real_bench_dashi combu-v2-1.32M-Q8_0.gguf items.tsv 4 5 --skip-root-lse
```

`items.tsv` は1行ごとに `dataset<TAB>prefix_ids(カンマ区切り)<TAB>cand0_ids|cand1_ids|...` の形式をとります。主なオプションは次のとおりです。

- `--skip-root-lse`：全候補で共通する Prefix-Trie ルートノードの `log_softmax` を省略します（候補間の対数確率差・順位は数学的に完全一致します）。
- `--self-norm` / `--self-norm-shift <C>`：全語彙 `lm_head` と `log_softmax` をスキップし、各候補の実トークン行のみを疎内積で評価します（Self-Normalization 学習済みモデル向け）。
- `--max-loops <N>` / `--early-exit-margin <M>` / `--early-exit-min-loop <L>`：Looped Transformer モデルにおけるループ数上限と早期終了マージンを制御します。
- `--dump-details <PATH>`：各入力・各候補の詳細スコア（`total_lp`, `surf_sum`, `eos_lp`, `min_tok_lp`）を TSV 出力します。

---

## 主な機能

状態の表記：印のない項目は現行のコードに入っています。**［計画］**は未着手です。

- **外部依存ゼロの Pure-Rust 実装**：`std` のみで構成され、C/C++ ツールチェインや外部 BLAS を必要としません。IME デーモンへの静的リンクを前提に設計しています。
- **Direct GGUF `Q8_0` ローダーとファクタライズド `lm_head`**：読み込み時に `f16 -> f32` のブロックスケールを一度だけ展開し、32 要素ブロック単位の `Q8_0` 行列として保持します。`combu.d_emb_pad` を備えた SVD 均等化ファクタライズド `lm_head` に対応し、`1.62 MB` の極小 GGUF で量子化劣化を抑えます。
- **実行時 SIMD ディスパッチと 4×4 レジスタブロック GEMM**：x86_64 では実行時の CPU 機能判定により **AVX-512 VL+VNNI**（`_mm256_dpbusd_epi32`）・**AVX2+FMA**・スカラー実装を自動選択し、非 x86 環境ではスカラー実装へフォールバックします。
- **1-Pass Prefix-Trie 候補隔離スコアリング**：複数候補に共通する左文脈と候補先頭トークンを Prefix-Trie 上で共有しつつ、異なる候補間の注意（Attention）を完全に隔離します。`BatchScratch` の再利用と `KvCache::ensure_capacity` による自動拡張を備えています。
- **ハイブリッド Spin-Then-Park スレッドプール（`SpinPool`）**：層間の連続ディスパッチでは短時間（約 30µs）スピンして同期遅延を抑え、待機時は `Condvar` でスリープします（常駐 IME デーモンでアイドル CPU 0%）。並列呼び出しやパニック発生時の健全性をユニットテストで検証しています。
- **Looped Transformer・Self-Norm・Early-Exit オプション**：`combu.n_loops`・`loop_emb`・input-injection 残差（`x = x + x0`）、`--self-norm`（定数シフト付き疎内積）、および問題単位 Early-Exit を同一推論パスで切り替えられます。
- **Cross-Candidate Set-Attention Head のネイティブ組込み ［計画］**：`Combu v2` の `+14.3k` パラメータ Set-Attention Head を `dashi.rs` 単体で完結実行できるようにする予定です。
- **`Combu v3` Zero-Transformer カーネル ［計画］**：Self-Attention と KV-Cache を完全排除した次期 `Combu v3`（2-Hash Bigram Engram・Causal Depthwise Conv・MinGRU / Low-Rank Gated DeltaNet・Micro-MoE・Learnable Shifted Self-Norm）向けの `O(1)` 状態 CPU カーネルを追加予定です。

> [!NOTE]
> **現在の提供範囲と制約**
> - **Set-Attention Head**：[`4ltena/combu-v2-1.32M`](https://huggingface.co/4ltena/combu-v2-1.32M) の最高精度（`AJIMEE-200 67.0% @ K=8`）には `+14,274` パラメータの Cross-Candidate Set-Attention Head（`model.safetensors` に同梱）が含まれます。現行 `dashi.rs v1.1.0` 単体は `Q8_0` バックボーンの対数確率計算を担い、Set-Attention Head のネイティブ実行は未実装です。
> - **プレフィックス再利用**：1 トークンずつの `forward_token` 経路では `KvCache::rewind` による `O(1)` 巻き戻しが可能ですが、一括スコアリング経路（`score_candidates_*`）は呼び出しごとに共有プレフィックスをプリフィルします。
> - **SIMD 最適化対象**：明示的 SIMD カーネルは x86_64（AVX-512 VL+VNNI / AVX2+FMA）向けであり、ARM64（NEON）向け最適化カーネルは未実装です（スカラー経路で動作します）。

---

## ベンチマーク（純 CPU・アイドル実測）

Ryzen 9 9950X のアイドル環境で、[`Combu v2`](https://huggingface.co/4ltena/combu-v2-1.32M)（`combu-v2-1.32M-Q8_0.gguf`, `1.62 MB`）に対し全 250 件の実 IME 入力（`AJIMEE-200` 200 件 + `LREC-50` 50 件、各入力 5 回反復の中央値、`--skip-root-lse` 厳密計算）を測定しました。

### 1. モデル別・スレッド別レイテンシ

| 構成（`dashi.rs` v1.1.0, SVD 均等化 `Q8_0`） | GGUF サイズ | スレッド | 候補数 (`K`) | `AJIMEE-200` `p50` | `AJIMEE-200` `p95` | `LREC-50` `p50` | `LREC-50` `p95` |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| **Combu v2 (`Q8_0`, Exact)** | **1.62 MB** | **4T** | **8** | **0.95 ms** | **3.11 ms** | **1.63 ms** | **3.21 ms** |
| **Combu v2 (`Q8_0`, Exact)** | **1.62 MB** | 4T | 20 | **1.29 ms** | **6.09 ms** | **3.59 ms** | **8.68 ms** |
| **Combu v2 (`Q8_0`, Exact)** | **1.62 MB** | 1T | 8 | 3.03 ms | 10.58 ms | 5.30 ms | 10.58 ms |
| *(参考)* `zenz-v3.2-small` (`Q5_K_M`, beam-4) | 70.3 MB | 4T | — | 170.9 ms | 571.8 ms | 271.0 ms | 427.1 ms |

### 2. ステージ別内訳（`AJIMEE-200` `p50`, 4T）

| ステージ | `Combu v2` (`K=8`, 4T) | `Combu v2` (`K=20`, 4T) |
| :--- | ---: | ---: |
| Prefix Prefill | 0.01 ms | 0.01 ms |
| 4L GQA Trie Pass | 0.48 ms | 0.64 ms |
| Factorized `lm_head` (`Q8_0`) | 0.21 ms | 0.30 ms |
| `log_softmax` (`--skip-root-lse`) | 0.20 ms | 0.28 ms |
| Trie Build & Sync | 0.05 ms | 0.06 ms |
| **合計（モデル推論 `p50`）** | **0.95 ms** | **1.29 ms** |

**測定結果を読む際の注意点（限界）**
- **測定範囲**：上表は `dashi.rs` によるニューラルバックボーン推論単体の時間です。エンドツーエンド遅延には辞書ラティス生成（Mozc `0.09 ms`）、トークン化（`~0.04 ms`）、および任意の Set-Attention Head（`~0.02 ms`）が別途加わります。
- **キャッシュ常駐前提**：GGUF モデルをメモリへ常駐させた状態での計測であり、プロセス起動時の初回読み込み時間は含みません。
- **変換精度**：各ベンチマーク（`AJIMEE-200` / `LREC-50` / `DEV500` / `everyday` / `newwords` / `mozc_eval`）の精度詳細はモデルカード [**`4ltena/combu-v2-1.32M`**](https://huggingface.co/4ltena/combu-v2-1.32M) を参照してください。

---

## モジュール構成

| ファイル | 役割 |
| :--- | :--- |
| [src/lib.rs](src/lib.rs) | クレート公開 API の再エクスポートとユニットテスト（`Q8_0` 精度・`KvCache`・`SpinPool` 健全性） |
| [src/gguf.rs](src/gguf.rs) | GGUF v2/v3 ヘッダ・メタデータ（`combu.n_loops` / `combu.d_emb_pad` 等）・テンソル読み込み |
| [src/quant.rs](src/quant.rs) | `Q8_0` 事前アンパック、AVX-512 VL+VNNI / AVX2+FMA / スカラー 4×4 ブロック GEMM と疎内積 |
| [src/model.rs](src/model.rs) | `DashiModel`、共有 Prefix KV、1-Pass Prefix-Trie 隔離スコアリング、`ScoreOptions` 実装 |
| [src/pool.rs](src/pool.rs) | ハイブリッド Spin-Then-Park スレッドプール（`SpinPool`） |
| [src/bin/real_bench_dashi.rs](src/bin/real_bench_dashi.rs) | 実入力 TSV ベンチマーク・詳細スコアダンプ用 CLI |
| [src/bin/bench_dashi.rs](src/bin/bench_dashi.rs) | 固定長入力（`Lp=18, K=3x4`）の簡易マイクロベンチマーク CLI |

---

## 開発と検証

```sh
cargo test --release
cargo build --release
```

---

## 関連モデル・リポジトリ

- [**`4ltena/combu-v2-1.32M`（HuggingFace）**](https://huggingface.co/4ltena/combu-v2-1.32M)：`Combu v2` の学習済み重み（`combu-v2-1.32M-Q8_0.gguf` / `model.safetensors` / `config.json` / `tokenizer.json`）および精度・レイテンシ検証結果を公開しています。

---

## 設計判断と取り入れた技術

<details>
<summary><strong>実装済みの設計判断（v1.1.0）</strong></summary>

- **1-Pass Prefix-Trie 候補隔離スコアリング**：複数候補が共有する左文脈と先頭トークンの計算を Trie で統合しつつ、注意マスクを各ノードの祖先集合のみへ限定します。これにより、候補数を増やした際の計算量と KV 複製を大幅に抑え、候補間の情報漏洩を構造的に防いでいます。
- **SVD＋直交回転均等化によるファクタライズド `Q8_0` 量子化**：低ランク埋め込み（`d_emb = 40 -> d_model = 160`）では特異値比が極端に偏り（最大約 62 倍）、素朴な `Q8_0` 量子化で精度が低下します。オフライン変換時に SVD＋ランダム直交回転で列スケールを均等化し、`dashi.rs` 側で `d_emb_pad = 64` として 2 段 `Q8_0` 行列積を実行することで、量子化誤差とメモリフットプリント（`1.62 MB`）を両立しています。
- **Trie ルートノード LSE の数学的省略（`--skip-root-lse`）**：候補先頭トークンを予測する Trie ルートノード（node 0）の分配関数 $\log Z_0$ は全候補に共通する定数であり、候補間の対数確率差および順位に一切寄与しません。これを省略することで、精度を 1 ビットも変えずに `lm_head + log_softmax` の演算量を削減しています。
- **ハイブリッド Spin-Then-Park（`SpinPool`）**：1 ms 未満の短時間推論では OS スレッド起床レイテンシが支配的になるため、層間同期のみ数十マイクロ秒スピンし、推論完了後は即座に `Condvar` で待機して常駐時のアイドル CPU 消費をゼロに保ちます。

</details>

<details>
<summary><strong>次期設計（Combu v3 向け計画）</strong></summary>

- **Zero-Transformer（`O(1)` 状態）推論カーネル**：Self-Attention・RoPE・KV-Cache を廃し、2-Hash Bigram Engram・Causal Depthwise Conv・線形時間再帰（MinGRU / Low-Rank Gated DeltaNet）・疎 Micro-MoE のみで `0.25〜0.35 ms` 級の純 CPU 推論を目指しています。
- **Learnable Shifted Self-Norm**：学習時から $\log Z \approx c_{\mathrm{sn}}$ へ安定化させたモデルを `--self-norm --self-norm-shift` で評価し、全語彙 `8,704` 次元の `log_softmax` ボトルネックを完全に排除します。

</details>

---

## ライセンス

[Apache License 2.0](LICENSE) で公開しています。
