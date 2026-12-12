# 01 — The Big Picture (System Overview)

> **In one line:** This system reads official company financial reports, connects facts across companies and dates, and answers hard questions using real quotes instead of guessing.

---

## 1. What Problem Are We Solving?

Imagine you ask a normal AI search tool (basic RAG):

> *"If TSMC has a factory delay, how could that hurt NVIDIA's chips and Microsoft's cloud business—and did anything change in the latest update?"*

A **basic RAG system** (chop text → vector search → LLM) fails here for **3 simple reasons**:

1. **It cannot connect dots across different companies.**
   - TSMC's report talks about making chips.
   - NVIDIA's report talks about buying chip capacity from TSMC.
   - Microsoft's report talks about buying NVIDIA GPUs.
   - Normal search looks for similar words in one chunk at a time—it misses the chain: `TSMC → NVIDIA → Microsoft`.

2. **It breaks financial tables.**
   - Cutting text every 500 words splits a table in half.
   - You lose the column dates, row names, or labels like `"in millions"`, turning real numbers into garbage.

3. **It mixes old facts with brand-new updates.**
   - A yearly report (`10-K` or `20-F`) is the big baseline.
   - A breaking update (`8-K` or `6-K`) changes something today.
   - Normal search treats both like equal text chunks and gets confused about what is true *right now*.

---

## 2. Which Companies & Files Does This System Use?

We focus on **3 connected companies** in the AI chip and cloud supply chain:

| Company | Stock Ticker | Yearly Report (Big Baseline) | Live Updates (What Changed Recently) |
| :--- | :--- | :--- | :--- |
| **TSMC** | `TSM` | `20-F` (used by non-US companies) | `6-K` (earnings, monthly revenue, big news) |
| **NVIDIA** | `NVDA` | `10-K` (used by US companies) | `8-K` (earnings, leadership, major deals) |
| **Microsoft** | `MSFT` | `10-K` (used by US companies) | `8-K` (earnings, leadership, major deals) |

---

## 3. Big Picture Diagram

Think of the system in **two separate halves**:

- **Part A (Offline / Setup):** Runs when new SEC files arrive. Cleans them and saves them into **2 databases**.
- **Part B (Online / Live):** Runs when a user asks a question. Searches those 2 databases safely and checks its own proof before replying.

```mermaid
flowchart TB
    subgraph PART_A["PART A: OFFLINE (Prepare & Store Data Once)"]
        direction TB
        A1["1. Download SEC Files (10-K, 20-F, 8-K, 6-K)"]
        A2["2. Clean HTML & Keep Tables Whole (No AI Used)"]
        A3["3. Split into Clean Chunks with Fixed IDs"]
        A4["4A. Qdrant DB (Search Exact Words, Numbers & Tables)"]
        A5["4B. Extract Links + Merge Same Names (TSMC = Taiwan Semiconductor)"]
        A6["4C. Neo4j Graph DB (Company Links, Dates & Summaries)"]

        A1 --> A2 --> A3
        A3 --> A4
        A3 --> A5 --> A6
    end

    subgraph PART_B["PART B: ONLINE (Answer a User Question)"]
        direction TB
        B1["1. User Asks a Question"]
        B2{"2. Router: What Kind of Question Is This?"}
        B3["Search Qdrant (Text & Tables)"]
        B4["Use Safe Neo4j Tools (Paths, Dates & Summaries)"]
        B5{"3. Proof Check: Do We Have Real Quotes?"}
        B6["4. Stream Answer Live to User"]
        B7{"5. Budget Left? (Max Loops & Tokens)"}
        B8["Try Better Search"]
        B9["Stop & Say: Not Enough Proof"]

        B1 --> B2
        B2 -- "Fact or Table" --> B3
        B2 -- "Links, Dates or Summary" --> B4
        B3 -. "Shares neo4j_node_ids" .-> B4
        B3 --> B5
        B4 --> B5
        B5 -- "Yes" --> B6
        B5 -- "No" --> B7
        B7 -- "Yes" --> B8 --> B2
        B7 -- "No" --> B9
    end
```

---

## 4. How Everything Works Together (5 Simple Steps)

1. **Clean first with normal code, not AI.**
   - Plain Python code strips hidden HTML junk, keeps tables intact, and gives every chunk a fixed `chunk_id`.
   - This saves money and gives the exact same clean output every time.

2. **Store data in two databases that help each other.**
   - **Qdrant** is great at finding *exact text, numbers, and tables*.
   - **Neo4j** is great at following *links across companies and dates*.
   - Every chunk in Qdrant carries `neo4j_node_ids`, so finding a paragraph lets you jump straight into the graph.

3. **Merge duplicate company names before saving.**
   - Names like `"TSMC"` and `"Taiwan Semiconductor Manufacturing Co., Ltd."` are merged into **one** clean node so links do not split apart.

4. **Keep the AI agent on a tight leash.**
   - Instead of letting the AI invent raw database queries (which often break), we give it **4 small, safe tools** and a **strict limit** on how many times it can retry.

5. **Check proof before answering.**
   - Every claim must match real quotes or tables from the filings.
   - If proof is missing after the retry limit, the system stops and refuses to guess.

---

## 5. System Design Rule to Remember

> **Rule #1:** Do not build a complex graph and agent system just because it sounds cool. Build it **only** when simple text search breaks on **multi-step connections**, **changing dates**, or **strict accuracy**.

---

**Next Note:** `02_tech_stack.md` — What tools we picked for each box above, and why.
