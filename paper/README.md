# NCM-GPT1 gradient-training papers

Formal model name: **NCM-GPT1**.

- English: [`en/`](en/) — [`en/NCM-GPT1-gradient-training-en.pdf`](en/NCM-GPT1-gradient-training-en.pdf), [`en/main.pdf`](en/main.pdf)
- 繁體中文: [`zh/`](zh/) — [`zh/NCM-GPT1-gradient-training-zh.pdf`](zh/NCM-GPT1-gradient-training-zh.pdf), [`zh/main-zh.pdf`](zh/main-zh.pdf)

Build from the language directory:

```bash
latexmk -pdf main.tex
latexmk -xelatex main-zh.tex
```

The first command is for `en/`; the second is for `zh/`.

# NCM-GPT1 梯度訓練論文

正式模型名稱：**NCM-GPT1**。

- 英文：[`en/`](en/) — [`en/NCM-GPT1-gradient-training-en.pdf`](en/NCM-GPT1-gradient-training-en.pdf)、[`en/main.pdf`](en/main.pdf)
- 繁體中文：[`zh/`](zh/) — [`zh/NCM-GPT1-gradient-training-zh.pdf`](zh/NCM-GPT1-gradient-training-zh.pdf)、[`zh/main-zh.pdf`](zh/main-zh.pdf)

在各語言目錄內編譯：

- 英文（`en/`）：`latexmk -pdf main.tex`
- 繁體中文（`zh/`）：`latexmk -xelatex main-zh.tex`
