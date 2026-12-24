# Looped MoE CPU

[English](README.en.md) · [モデルとライセンス](https://huggingface.co/nken1007/looped-moe-cpu-gguf) · [性能と数値検証](VALIDATION.md)

**Powered by Neutrino, Fermion Research**

Fermion Research が公開した言語モデル Neutrino-2 を、Linux の CPU だけで動かす非公式の C++17 推論エンジンです。日本語のチャット画面、ターミナルからの質問、ローカル HTTP API を利用できます。

## コマンド一つで起動

必要なものは x86-64 Linux、glibc 2.35 以降、AVX-512 VNNI と VBMI2 に対応する CPU、GCC・G++ 12 以降、Git、[uv](https://docs.astral.sh/uv/) です。標準設定ではメモリ 16 GiB 以上とディスクの空き 8 GB 以上を推奨します。起動時に CPU の命令セットを確認します。

**モデルには [Fermion Community License 1.1](https://huggingface.co/nken1007/looped-moe-cpu-gguf/blob/main/LICENSE) が適用されます。ダウンロードや利用は規約への同意を伴います。実行前にご確認ください。**

```sh
uvx --from git+https://github.com/nken-eccs/looped-moe-cpu.git@v0.1.0 looped-moe-cpu
```

端末に `Chat ready` が出たら、同じ端末のブラウザで **[http://127.0.0.1:3000](http://127.0.0.1:3000/)** を開きます。終了は Ctrl+C です。次回も同じコマンドを使えます。

初回は Python の依存パッケージを用意し、指定した版の ggml と専用コードをビルドします。続いて Hugging Face から本体、先読みモデル、トークナイザーなど約 6.17 GB を取得し、SHA-256 を照合します。モデル用のアカウントや API キーは不要です。ビルド結果とモデルは通常 `~/.cache/looped-moe-cpu/` に保存され、変更がなければ再利用します。質問は端末内で処理します。

### uv を使わない場合

Python 3.10 以降、venv、pip が使える環境では次の方法でも起動できます。初回は書き込み可能なディレクトリで実行してください。

```sh
git clone --depth 1 --branch v0.1.0 https://github.com/nken-eccs/looped-moe-cpu.git && ./looped-moe-cpu/run.sh
```

2 回目以降は `./looped-moe-cpu/run.sh` を実行します。スクリプトは uv があればそれを使い、なければリポジトリ内の仮想環境にインストールします。

## 使い方

起動コマンドの末尾に必要な引数を追加できます。

| 引数 | 動作 |
| --- | --- |
| `--prompt '日本の首都は？'` | 端末で 1 回だけ回答して終了 |
| `--max-tokens 64` | 端末での回答上限を指定。既定値 128、最大 512 |
| `--port 8080` | チャット画面のポートを変更 |
| `--threads 4` | CPU スレッド数を指定。既定値 4 |
| `--slots 0` | 展開済みのエキスパートの保持を無効にしてメモリを節約。既定値 35 |
| `--no-draft` | 先読みを無効化。初回は両モデルを取得 |
| `--model-dir /path/to/files` | 配布ファイル一式があるローカルディレクトリを使用。ハッシュを照合 |
| `--build-only` | モデルを取得せずエンジンをコンパイル |

サーバー起動中は次のように質問できます。

```sh
curl -sS http://127.0.0.1:3000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"neutrino-2","messages":[{"role":"user","content":"日本の首都は？"}],"max_tokens":32}'
```

`stream: true` による逐次出力、`GET /health`、`GET /v1/models` に対応します。認証機能はありません。ローカルの 127.0.0.1 だけで待ち受けます。

## 仕組みと制限

- 本体は約 264 億パラメータです。先頭 6 層、中央 12 層を 3 周、末尾 6 層の順に処理し、48 回の各処理で独立した履歴を持ちます。各トークンで 128 個から 8 個のエキスパートを選びます。
- 専用の Trellis 演算と Q8_0 行列積を使います。3 層の先読みモデルが提案した候補を本体で検証し、本体の最高スコアと一致する範囲だけを採用します。
- 対応するのはリンク先の GGUF 2 ファイルとトークナイザーです。他のモデルへの差し替えには対応しません。テキストのみ、思考モードなし、同時に 1 件、会話の合計上限は 4,096 トークンです。回答には誤りが含まれる場合があります。
- CPU やコンパイラにより速度や数値は変わります。検証した環境と実測値は [VALIDATION.md](VALIDATION.md) に記載しています。

## ライセンス

エンジンのコードは [MIT](LICENSE) です。[第三者コード](THIRD_PARTY.md) の表示を保持してください。モデル、先読み用の重み、トークナイザーには [Fermion Community License 1.1](https://huggingface.co/nken1007/looped-moe-cpu-gguf/blob/main/LICENSE) が適用されます。商用利用には登録や別途契約が必要な場合があります。本プロジェクトは Fermion Research と提携していません。
