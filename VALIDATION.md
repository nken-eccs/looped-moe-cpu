# 検証方法と結果

**Powered by Neutrino, Fermion Research**

## 推論結果の照合

配布用の C++ ソースを GCC 14.2 でビルドし、AMD EPYC 9V74 上で、同じ GGUF を使った開発時の参照結果と比較しました。メモリ節約のため照合時は `N2_SLOTS=0` を指定しました。

| テスト | 確認した内容 | 結果 |
| --- | --- | --- |
| [verify.py](tests/verify.py) | 日英の質問、コード、長い入力、追質問など 8 件。出力、停止理由、トークン列、履歴の再利用と本体のスコア | 133 ベクトル一致 |
| [boundary.py](tests/boundary.py) | 1,333 トークンの入力で、キャッシュの境界、窓の折り返し、デコード、状態復元を 19 回照合 | 29 ベクトル一致 |

各ベクトルについて語彙全体の 200,058 個の FP32 スコアをバイト列にし、SHA-256 を [通常の参照値](tests/reference.jsonl) と [境界の参照値](tests/boundary.json) に照合します。対象は同じ量子化済み重みでの回帰テストです。元のサーバー向けモデルに対する精度評価や、未検証の入力での一致保証は行っていません。CPU、コンパイラ、数学ライブラリの違いでもハッシュは変わり得ます。

リポジトリのルートで実行してください。初回は [モデルの利用条件](https://huggingface.co/nken1007/looped-moe-cpu-gguf/blob/main/LICENSE) をご確認ください。サーバーを停止してから実行するとメモリを節約できます。

```sh
./run.sh --slots 0 --prompt '日本の首都は？'
lib=$(./run.sh --build-verifier | tail -n 1)
models="${XDG_CACHE_HOME:-$HOME/.cache}/looped-moe-cpu/models/60ea92be5326da0be6129c25b06f08b45128a06e"
N2_SLOTS=0 uv run --no-project --with . python tests/verify.py "$lib" "$models"
N2_SLOTS=0 uv run --no-project --with . python tests/boundary.py "$lib" "$models"
```

## 開発時の速度比較

以下は公開用パッケージを作る前に、最適化済みの llama.cpp ベースの実装と専用エンジンの開発版を比較した記録です。公開版の速度は利用環境で測定してください。

AMD EPYC 9V74、4 vCPU、メモリ 16 GiB、4 スレッド、キャッシュ 35 スロットで、同じ本体と先読みモデルを使用しました。日本語の 3 問を 1 周ウォームアップ後、各 3 回、最大 24 トークンで逐次出力し、ローカル HTTP クライアントで計測しました。9 件とも生成テキストと停止理由が一致しました。

| 指標 | [比較元](benchmarks/ref-http.jsonl) | [専用エンジン開発版](benchmarks/new-http.jsonl) |
| --- | ---: | ---: |
| 最初の文字列までの時間の中央値 | 1.678 秒 | 1.297 秒 |
| 生成速度の中央値 | 6.298 tok/s | 7.174 tok/s |
| 全生成区間を合算した速度 | 5.732 tok/s | 6.601 tok/s |
| 9 件の合計所要時間 | 42.314 秒 | 35.795 秒 |

生成速度は先頭の出力から最後の出力までの時間と、先頭を除いた生成トークン数から計算します。小規模な短文テストのため、長文や異なる機種での結果は変わります。

`python3 benchmarks/compare.py` で記録済みの 2 ファイルを再集計できます。現在のサーバーを計測する場合は、既定のポート 3000 で起動し、別端末で次を実行します。

```sh
python3 tests/smoke.py --port 3000
python3 benchmarks/bench_http.py --repeat 1 --out /tmp/looped-warmup.jsonl
python3 benchmarks/bench_http.py --out /tmp/looped-current.jsonl
python3 benchmarks/compare.py benchmarks/ref-http.jsonl /tmp/looped-current.jsonl
```
