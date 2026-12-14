<div align="center">

<sub>SAMSUNG INNOVATION CAMPUS · AI COURSE CAPSTONE</sub>

# Pixel sang Code

**Turn a screenshot into an editable web page**

`UI screenshot` &nbsp;→&nbsp; `Qwen3-VL-4B + QLoRA` &nbsp;→&nbsp; `HTML · CSS · JavaScript`

[Demo walkthrough](#demo-walkthrough) · [Method](#method) · [Evaluation results](#evaluation-results) · [License](#license)

</div>

---

## One screenshot, three source files

**Pixel sang Code** is a desktop prototype that turns UI screenshots into web source code using a vision–language model. It uses the visible layout, colors, and components to generate HTML and CSS, then writes JavaScript for interactions it infers from the screenshot.

## Demo walkthrough

1. Launch the desktop app from the internal demo build and select a UI screenshot.
2. Click **Sinh mã nguồn** (Generate source code) and follow the output in the HTML, CSS, and JavaScript tabs.
3. Preview the rendered page, try its controls, and export the source files as a ZIP for editing.

| File | What it contains |
| :--- | :--- |
| `index.html` | Page structure and content |
| `style.css` | Layout, colors, and visual styles |
| `script.js` | Interaction logic and event handlers |

## Method

```mermaid
flowchart LR
    A["UI screenshot"] --> B["Qwen3-VL-4B<br/>fine-tuned with QLoRA"]
    B --> C["Split into HTML, CSS, and JavaScript"]
    C --> D["Preview in the desktop app"]
    C --> E["Export source files as a ZIP"]
```

We used screenshot–code pairs from **WebSight** to teach the model to recreate page layouts. We added synthetic interfaces with interactions such as filtering a list and updating a shopping cart. QLoRA kept the quantized base weights frozen while training the LoRA adapter. Each training target followed the same format with three code blocks ordered as HTML, CSS, and JavaScript.

## Evaluation results

We compared the base and fine-tuned models on **26 screenshots**. The JavaScript interaction score comes from **10 test cases**.

| Metric | Base model | Fine-tuned model |
| :--- | ---: | ---: |
| Outputs with all three code blocks | 21/26 | **26/26** |
| Pages that passed the rendering check | 21/26 | **22/26** |
| CLIP image similarity | 0.7163 | **0.7985** |
| SSIM structural similarity | 0.6903 | **0.7594** |
| JavaScript interaction score | 60.00% | 53.33% |

After fine-tuning, every output contained all three code blocks and the rendered pages scored higher on both visual similarity metrics. The interaction score fell by **6.67 percentage points**. A screenshot captures one state of the interface, so behaviors such as opening a dialog or preserving state need their own tests.

---

*This overview accompanies the Samsung Innovation Campus capstone submission. The Kaggle notebooks, LoRA weights, API implementation, and detailed technical report are maintained in the internal project files.*

## License

The original materials published in this capstone submission are licensed under the [MIT License](LICENSE).
