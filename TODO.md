# To-do

- **Replace `use_container_width`.** Streamlit says it "will be removed after
  2025-12-31". It still works because `requirements.txt` pins
  `streamlit==1.53.0`, but do this before upgrading Streamlit:
  `use_container_width=True` → `width="stretch"`,
  `use_container_width=False` → `width="content"` (buttons, dataframes, charts).
- **Speed up the Transfer Planner** (about 70 s on first load locally).
