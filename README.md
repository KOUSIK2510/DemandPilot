# 📦 DemandPilot — Pitch Deck (6 Slides)

> **Hackathon Pitch Deck & Executive Overview**  
> *Project:* DemandPilot — AI Co-Pilot for E-Commerce Demand, Dynamic Pricing & Inventory Planning  
> *Author:* Kousik Sarma Lakkaraju (`@kousik sarma lakkaraju`) & Team

---

## Slide 1: Title & Team
### *DemandPilot — Never Overstock. Never Sell Too Cheap.*

- **Idea Name:** DemandPilot
- **Tagline:** An AI co-pilot that forecasts category demand, then recommends the optimal discount and the right inventory buffer together—with plain-language explanations.
- **Team Name:** Team KartAI
- **Team Members & Roles:**
  - **Kousik Sarma Lakkaraju** — *Lead ML Engineer & Product Architect* (Pipeline design, time-series backtesting, Streamlit UI)
  - **Co-Builder / Data Specialist** — *Data & Evaluation Engineer* (Data validation, baseline benchmarking, error distribution analysis)

---

## Slide 2: The Problem
### *The Twin Dilemma: E-Commerce Sellers Are Flying Blind*

- **Who Faces It:** 
  - **Independent Online Sellers & SMB Merchants:** Guessing inventory purchase quantities and discount percentages weeks in advance.
  - **Shoppers:** Frustrated by sudden stockouts on high-demand items or fake, volatile flash sales.
  - **Platform Marketplaces:** Lose commission when sellers stock out or margin-collapse from panic discounting.
- **Core Friction:**
  - **Siloed Decisions:** Sellers treat pricing and inventory as separate problems, but they are inextricably linked.
  - **Stockout vs Overstock Penalty:** Overstocking traps working capital and leads to distress sales (up to 47.5% inventory excess); stockouts forfeit immediate revenue.
  - **Festival Over-Discounting:** Sellers panic-discount during peak seasons (averaging 44.9% discounts) under the illusion of driving growth, eroding margins without maximizing total revenue.

---

## Slide 3: The AI Solution
### *One-Line Pitch & Unfair Advantage*

> **DemandPilot forecasts category demand, then recommends the best discount and the right stock level together—with a one-sentence plain-language reason for every recommendation.**

- **What Makes It Different:**
  1. **Joint Optimization (Price + Stock):** Solves price sensitivity and stock requirement as a single unified system, not two disconnected tools.
  2. **Empirical Risk Buffers (No Guesswork):** Uses the 80th percentile of past under-forecast errors measured on historical validation windows, replacing arbitrary "rule-of-thumb" safety stock.
  3. **Zero-Setup Usability:** A seller only needs to upload a raw CSV. No data science knowledge or complex pipeline configuration required.
  4. **Transparent AI (Plain Language):** Every recommendation is justified with an instant one-sentence explanation (LLM or template fallback), building trust with non-technical sellers.

---

## Slide 4: How It Works & Tech Stack
### *End-to-End Pipeline & Architecture*

- **User Flow:**
  ```mermaid
  flowchart LR
    A["1. Upload Sales CSV"] --> B["2. Automated Cleaning & Date Parsing"]
    B --> C["3. Time-Ordered Demand Forecast"]
    C --> D["4. Joint Simulation Engine"]
    D --> E["5. Interactive Streamlit Co-Pilot"]
  ```

- **Key Features:**
  - **Time-Ordered Demand Forecasting:** Evaluates category/zone trends strictly chronologically (no future data leakage).
  - **Discount vs. Revenue Index Curve:** Simulates discounts from 10% to 65% in 2.5 pp increments across Normal and Festival seasons.
  - **Dynamic Stock Sizing:** Computes target stock $= \text{Forecast} \times (1 + \text{Buffer}_{80})$ with empirical 50th–95th percentile uncertainty bands.
  - **Live Scenario Simulator:** Dragging the discount slider immediately re-calculates projected monthly demand, revenue index, and reorder levels.

- **Tech Stack:**
  - **Language & Core:** Python 3.9+, Pandas, NumPy
  - **Machine Learning:** Scikit-Learn (`HistGradientBoostingRegressor`, `Ridge`) — lightweight, robust, runs locally in seconds without GPU requirements.
  - **Frontend / Dashboard:** Streamlit + Plotly interactive charts.
  - **Language Model Integration:** Google Gemini API (`gemini-1.5-flash`) for plain-language reasoning, with built-in template fallback.

---

## Slide 5: Real Impact & Empirical Results
### *Proven Performance on Benchmark Data*

*All results verified on 36-month Indian E-Commerce dataset (30,600 orders) & UCI Online Retail II (1.04M transactions).*

| Metric | Traditional / Naive Rule | DemandPilot (HGB) | Concrete Seller Impact |
|---|---|---|---|
| **Demand Forecast MAE** | 16.32 units | **12.97 units** | **+20.5% accuracy gain** over baseline |
| **Festival Pricing Sweet Spot** | 44.9% avg discount | **22.5% optimal discount** | **+5.8% revenue index gain** by avoiding over-discounting |
| **Normal Season Sweet Spot** | 38.2% avg discount | **25.0% optimal discount** | **+2.1% revenue index gain** |
| **Lost Sales from Stockouts** | 1.9% | **0.6%** | **68% reduction in lost sales** |
| **Unsold Excess Inventory** | 47.5% excess | **16.3% excess** | **31.2 percentage point capital saving** |

- **Who Benefits:**
  - **Sellers:** Frees up locked working capital while capturing peak-demand revenue.
  - **Shoppers:** Reliable product availability at fair, transparent discounts.
- **Growth Potential:**
  - Expand from category-level aggregates to SKU-level hierarchical bayesian forecasting.
  - Direct Shopify, WooCommerce, and Amazon Seller Central API connectors.

---

## Slide 6: Buildathon MVP & 2-Day Final Delivery
### *What We Built: Round 1 Core + Round 2 Enterprise Expansion*

- **Round 1 Core Engine (Delivered):**
  - [x] Stage 1: Ingestion & automated sanitization (`load_data.py`) for Kaggle + UCI datasets.
  - [x] Stage 2: Time-ordered backtesting engine (`kaggle_backtest.py`) with 4-model comparison (+20.5% MAE gain).
  - [x] Stage 3: Revenue index vs discount simulation curve (`discount_simulation.py`).
  - [x] Stage 4: Empirical buffer stock optimizer (`stock_suggestion.py`).
  - [x] Stage 5: Full Streamlit interactive dashboard (`app.py`) with live sliders and dual curves.

- **Round 2 Enterprise Features (Delivered & Complete):**
  - [x] **Supplier Cost & Net Profit Optimization:** Added unit cost modeling to optimize for true **Net Profit (₹)** alongside Revenue Index, identifying margin-preserving discounts.
  - [x] **Multi-Channel Marketplace Analytics:** Unified tracking across Amazon India, Flipkart Marketplace, and Shopify D2C with cross-channel inventory rebalancing alerts.
  - [x] **Autonomous Risk Alert Center:** Real-time stockout velocity tracker (Days of Inventory) with one-click WhatsApp & Email dispatch drafts.
  - [x] **Official Purchase Order Generator:** Instant procurement sheet generator with one-click CSV and official signed **PDF Purchase Order** export (ReportLab).
  - [x] **Cloud Deployment Ready:** Pre-configured `.streamlit/config.toml` and dependencies for one-click deployment to Streamlit Community Cloud.

---
*Simulated on public benchmark data. DemandPilot is a hackathon MVP demonstration.*
