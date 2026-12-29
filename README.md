# LLM support ticket classifier

How much of a support ticket can a language model triage from the customer's message alone? This project uses **Llama 2 13B Chat** to classify 21 tickets, assign tags and severity, suggest a response window, and draft a reply for review.

[Explore the notebook and saved outputs](FINAL_NLP_Project_Learner_Notebook.ipynb) · [Open in Google Colab](https://colab.research.google.com/github/aishanids/llm-support-ticket-classifier/blob/main/FINAL_NLP_Project_Learner_Notebook.ipynb)

## Sample predictions

![Five predictions from the final prompt with categories, tags, severity, ETA, and draft replies. Row 3 shows a minor Wi-Fi issue with a 72-hour ETA.](https://github.com/user-attachments/assets/a7da9fed-8c05-499e-9829-4aa8d3205616)

The fourth row shows where the model’s suggested response window conflicts with the prompt. The draft replies are truncated in the notebook preview.

## One ticket, two decisions

Ticket `ST2023-009` describes a weak Wi-Fi signal near a router. The final prompt returned these fields alongside a draft reply.

| Field | Model output |
| --- | --- |
| Category | Technical Issues |
| Tag | Weak Wi-Fi Signal |
| Severity | Minor |
| ETA | Within 72 hours |

The prompt assigns **96 hours** to minor issues. The model chose **72 hours**, the window for moderate issues. A support team could let the model suggest severity, then use a lookup table to set the response window consistently.

## Results from the saved run

The first prompt classified **12 of 21 tickets** as technical issues. That’s twice the number classified as data recovery.

![First prompt, 21 tickets. Technical issues 12 (57.1%), Data recovery 6 (28.6%), Hardware issues 3 (14.3%).](images/ticket-categories.svg)

The final prompt rated **7 of 21 tickets** as critical or major. Of the five critical tickets, four had initially been classified as technical issues and one as data recovery.

![Final prompt, 21 tickets. Critical 5 (23.8%), Major 2 (9.5%), Moderate 6 (28.6%), Minor 8 (38.1%).](images/ticket-severity.svg)

<details>
<summary>View the counts by category and severity</summary>

| First prompt category | Critical | Major | Moderate | Minor | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Technical issues | 4 | 0 | 2 | 6 | 12 |
| Data recovery | 1 | 0 | 3 | 2 | 6 |
| Hardware issues | 0 | 2 | 1 | 0 | 3 |
| **Total** | **5** | **2** | **6** | **8** | **21** |

</details>

The notebook keeps the first prompt’s `Category` and the final prompt’s `category` in separate columns. They can disagree. For example, a laptop that would not start (`ST2023-007`) moved from technical issues to hardware issues. The category chart and table use the first pass, matching the notebook’s summary.

These figures describe the model’s predictions. The dataset has no human-verified labels for measuring accuracy.

## How it works

1. **Classify the ticket.** The first prompt asks for one of three issue categories. A Python function extracts the label from free text.
2. **Build a structured response.** Five more prompt variants introduce JSON output, then add tags, severity, an ETA, and a draft reply. Each variant runs against the ticket text.
3. **Analyze the predictions.** Python parses the JSON and pandas expands it into columns with `json_normalize`. The notebook groups tickets by category, severity, and ETA.

## Run in Google Colab

The saved outputs are available on GitHub without running the model. To reproduce the analysis, you need a GPU runtime and the original course CSV, which is excluded from this repository.

1. Open the notebook in Colab and select a GPU runtime.
2. Put `Support_ticket_text_data_mid_term.csv` in Google Drive. The required columns are `support_tick_id` and `support_ticket_text`.
3. Under **Loading the Dataset**, replace the path in `pd.read_csv(...)` with the path to your copy.
4. Run the cells in order. Authorize the Drive mount when prompted. The model-loading cells download [Llama 2 13B Chat in GGUF format](https://huggingface.co/TheBloke/Llama-2-13B-chat-GGUF).

The original run used `llama-cpp-python==0.2.45`, `huggingface_hub==0.20.3`, and the `Q5_K_M` model file. The notebook sets a 4,096-token context window and offloads 43 layers to the GPU. Reduce `n_gpu_layers` if GPU memory is limited.

## How to evaluate it

Have reviewers label category and severity independently, then compare the first and final prompts on the same tickets. Report per-category precision and recall alongside the number of invalid JSON responses, unexpected tags, and severity–ETA mismatches. These checks separate classification errors from failures to follow the output rules.
