"""Part B1 - Build & Audit Grounded SEBI Instruction Dataset.

Generates:
  - instruction_dataset.jsonl (strictly {"instruction", "response"} keys)
  - train_dataset.jsonl (80% split, seed=42)
  - eval_dataset.jsonl (20% split, seed=42)
  - instruction_dataset_annotated.json (includes source_doc & question_type for audit)
  - dataset_audit.json (automated quality-gate report)

Quality gates verified:
  1. Total pairs >= 40 (target: 54)
  2. Every response >= 30 words and 1-3 sentences
  3. Template diversity: no single 2-word or 3-word instruction prefix > 20%
  4. Coverage across all 6 SEBI documents and all 3 question types
     (factual, procedural, comparative)
  5. Verbatim-copy guard against domain_corpus/*.txt (max shared contiguous n-gram)
  6. Seeded random spot-check of 12 pairs printed for human inspection
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

SEED = 42
MIN_RESPONSE_WORDS = 30
MAX_TEMPLATE_SHARE = 0.20
TRAIN_RATIO = 0.80

CORPUS_DIR = Path("domain_corpus")
OUT_JSONL = Path("instruction_dataset.jsonl")
OUT_TRAIN = Path("train_dataset.jsonl")
OUT_EVAL = Path("eval_dataset.jsonl")
OUT_ANNOTATED = Path("instruction_dataset_annotated.json")
OUT_AUDIT = Path("dataset_audit.json")


# 54 grounded, paraphrased Q&A pairs (9 per SEBI document: 3 factual, 3 procedural, 3 comparative)
PAIRS: List[Dict[str, str]] = [
    # ==================== 1. SEBI AIF Regulations, 2012 ====================
    {
        "source_doc": "sebi_aif_2012",
        "question_type": "factual",
        "instruction": "What minimum corpus must a regular Alternative Investment Fund scheme maintain, and how does a social impact fund differ?",
        "response": "Each scheme of a regular Alternative Investment Fund is required to hold a corpus of at least twenty crore rupees under Regulation 10. Social impact funds receive a lower threshold, needing only a minimum corpus of five crore rupees per scheme to support socially oriented ventures.",
    },
    {
        "source_doc": "sebi_aif_2012",
        "question_type": "factual",
        "instruction": "How much minimum investment is required from an external investor versus an employee or director of an AIF or its manager?",
        "response": "A standard investor cannot contribute less than one crore rupees into an Alternative Investment Fund. However, employees or directors of the fund itself or of its manager benefit from a reduced entry floor of twenty-five lakh rupees.",
    },
    {
        "source_doc": "sebi_aif_2012",
        "question_type": "factual",
        "instruction": "Which sectors qualify for Category I Alternative Investment Fund registration under the 2012 framework?",
        "response": "Category I covers funds targeting start-ups, early-stage businesses, social ventures, SMEs, infrastructure, or other areas deemed socially or economically desirable by authorities. Sub-categories include venture capital funds, SME funds, angel funds, social impact funds, infrastructure funds, and special situation funds.",
    },
    {
        "source_doc": "sebi_aif_2012",
        "question_type": "procedural",
        "instruction": "Outline the conditions a Category III AIF must satisfy before engaging in leverage or borrowing.",
        "response": "Before using leverage or borrowing, a Category III fund must first secure consent from its investors and stay within maximum limits specified by SEBI. Thereafter, it must periodically report its overall leverage, cash-borrowing leverage, derivative or complex-product exposure, and primary leverage sources to both investors and the regulator.",
    },
    {
        "source_doc": "sebi_aif_2012",
        "question_type": "procedural",
        "instruction": "Describe how an applicant submits a complete AIF registration application under the First Schedule guidelines.",
        "response": "The applicant must use the prescribed registration form and file it together with all required supporting documents in compliance with the regulations. Every page needs to be legible, numbered, and originally signed or stamped, with lengthier details attached on separate sheets so the Board can evaluate the filing.",
    },
    {
        "source_doc": "sebi_aif_2012",
        "question_type": "procedural",
        "instruction": "Walk through how the AIF manager or sponsor fulfills the continuing-interest obligation.",
        "response": "The manager or sponsor must lock in its required stake directly as an investment inside the fund rather than substituting waived management fees. It must also clearly disclose the exact size and nature of that personal investment commitment to all fund investors.",
    },
    {
        "source_doc": "sebi_aif_2012",
        "question_type": "comparative",
        "instruction": "Compare the continuing-interest requirement for Category I/II AIFs with that of Category III AIFs.",
        "response": "For Category I and II funds, the manager or sponsor must keep at least 2.5 percent of the corpus or five crore rupees invested, whichever is lower. By contrast, Category III funds carry double that skin-in-the-game obligation: at least 5 percent of the corpus or ten crore rupees, whichever is lower.",
    },
    {
        "source_doc": "sebi_aif_2012",
        "question_type": "comparative",
        "instruction": "Contrast a Category I AIF with a Category III AIF in terms of strategy and leverage.",
        "response": "Category I funds back long-term, early-stage, SME, social, or infrastructure projects viewed as economically desirable and are generally aligned with developmental goals. Category III funds instead pursue diverse or complex trading strategies—such as hedge funds aiming for short-term gains—and may employ leverage including listed or unlisted derivatives.",
    },
    {
        "source_doc": "sebi_aif_2012",
        "question_type": "comparative",
        "instruction": "Differentiate between a standard AIF scheme and a Large Value Fund for accredited investors regarding investor eligibility.",
        "response": "A standard AIF scheme pools capital from eligible investors subject to the one crore rupee minimum contribution and general diversification norms. A Large Value Fund for accredited investors is a dedicated scheme restricted to accredited investors as defined by the regulations, allowing tailored regulatory flexibility.",
    },
    # ==================== 2. SEBI Mutual Funds Regulations, 2026 ====================
    {
        "source_doc": "sebi_mutual_funds_2026",
        "question_type": "factual",
        "instruction": "When do the SEBI Mutual Funds Regulations, 2026 take effect, and what statutory power underpins them?",
        "response": "The 2026 Mutual Funds Regulations come into force on April 1, 2026, replacing earlier provisions with the updated framework. SEBI enacted them by exercising its rule-making authority under section 30 read alongside section 11(2)(c) of the SEBI Act, 1992.",
    },
    {
        "source_doc": "sebi_mutual_funds_2026",
        "question_type": "factual",
        "instruction": "Define liquid net worth as used in the Mutual Funds Regulations, 2026.",
        "response": "Liquid net worth refers to unencumbered net worth deployed specifically in readily realizable liquid assets rather than illiquid holdings. Qualifying instruments span cash, treasury bills, scheduled commercial bank deposits, government securities and related repos, as well as eligible money market assets.",
    },
    {
        "source_doc": "sebi_mutual_funds_2026",
        "question_type": "factual",
        "instruction": "What share of a mutual fund trustee company's board must consist of independent directors?",
        "response": "Under Regulation 11(5), no less than two-thirds of the trustee company's board of directors must be independent directors. To preserve objectivity, those independent directors cannot be associates of the sponsor, the asset management company, or the trustee company itself.",
    },
    {
        "source_doc": "sebi_mutual_funds_2026",
        "question_type": "procedural",
        "instruction": "Explain the steps required for a trustee company to appoint an asset management company.",
        "response": "First, the asset management company must satisfy the fit-and-proper, track-record, and net-worth eligibility criteria and obtain SEBI's approval under Regulation 16(4). Once approved, the trustee company must secure prior Board approval before appointing the AMC and executing a formal investment management agreement incorporating the Third Schedule clauses.",
    },
    {
        "source_doc": "sebi_mutual_funds_2026",
        "question_type": "procedural",
        "instruction": "State the ways in which an asset management company's appointment can be formally terminated.",
        "response": "An AMC may be removed by the trustee company after winning majority approval from the trustee board, or upon the AMC's own request. Termination can also be triggered by direct regulatory orders from SEBI or by a resolution supported by at least 75 percent of the scheme's unit holders.",
    },
    {
        "source_doc": "sebi_mutual_funds_2026",
        "question_type": "procedural",
        "instruction": "Summarize how a sponsor can disassociate from an asset management company and its mutual fund.",
        "response": "A sponsor wishing to step away must first obtain SEBI's approval and follow the regulatory procedure specified by the Board. After disassociation, the existing asset management company is permitted to take over the sponsor role for that mutual fund under the applicable conditions.",
    },
    {
        "source_doc": "sebi_mutual_funds_2026",
        "question_type": "comparative",
        "instruction": "Distinguish between the roles of a trustee company and a custodian within a mutual fund structure.",
        "response": "The trustee company exercises oversight, holds fiduciary duties, and appoints or terminates the asset management company with SEBI's approval to safeguard unit holders. In contrast, the custodian focuses on safekeeping the mutual fund's physical or dematerialized securities, gold, silver, and other assets while delivering authorized custodial services.",
    },
    {
        "source_doc": "sebi_mutual_funds_2026",
        "question_type": "comparative",
        "instruction": "Why might unit holders' termination power differ in threshold from trustee board termination of an AMC?",
        "response": "A trustee board can initiate AMC termination with a simple majority of its directors because trustees continuously supervise fund operations and owe direct oversight duties. By contrast, removing an AMC through unit holders requires a supermajority resolution of at least 75 percent to ensure broad investor consensus before disrupting management.",
    },
    {
        "source_doc": "sebi_mutual_funds_2026",
        "question_type": "comparative",
        "instruction": "Assess the difference between Route 1 experience and Route 2 leadership requirements for mutual fund sponsors.",
        "response": "Route 1 evaluates a sponsor through its corporate history, requiring at least five years of active business operations in financial services. Route 2 accommodates newer sponsors that lack a five-year track record by requiring appointment of qualified key executives such as a CEO, COO, and Chief Risk Officer.",
    },
    # ==================== 3. SEBI PIT Regulations, 2015 ====================
    {
        "source_doc": "sebi_insider_trading_2015",
        "question_type": "factual",
        "instruction": "For how many years must a company preserve its structured digital database of UPSI sharing?",
        "response": "Organizations are required to preserve the structured digital database for at least eight years after the completion of the underlying transactions. If SEBI notifies the entity of an investigation or enforcement proceeding, the relevant entries must be retained even longer until those proceedings formally conclude.",
    },
    {
        "source_doc": "sebi_insider_trading_2015",
        "question_type": "factual",
        "instruction": "Meaning of 'financially literate' for a compliance officer under the Insider Trading Regulations?",
        "response": "Under the Explanation to the compliance officer definition, financially literate means having the competence to read and interpret core financial statements. Specifically, the individual must understand a company's balance sheet, profit and loss account, and statement of cash flows.",
    },
    {
        "source_doc": "sebi_insider_trading_2015",
        "question_type": "factual",
        "instruction": "How far back does the regulation look when determining whether someone qualifies as a 'connected person'?",
        "response": "The definition captures any individual associated with a company directly or indirectly during the six months immediately preceding the act in question. Covered ties include frequent communication with officers, employment, directorship, fiduciary or contractual relationships, or professional and business engagements.",
    },
    {
        "source_doc": "sebi_insider_trading_2015",
        "question_type": "procedural",
        "instruction": "Detail the requirement for handling unpublished price sensitive information prior to certain permitted transactions.",
        "response": "When UPSI is shared for permitted non-open-offer transactions, it must be made generally available at least two trading days before the proposed transaction is executed. The board of directors determines the exact disclosure format to confirm it fairly and adequately presents all material facts.",
    },
    {
        "source_doc": "sebi_insider_trading_2015",
        "question_type": "procedural",
        "instruction": "Give the steps involved in adopting and using an approved trading plan under Regulation 5.",
        "response": "An insider submits a pre-formulated trading plan to the compliance officer, who reviews it and may demand declarations confirming no UPSI is held or that it will become public before execution. Once the compliance officer approves the plan, trades carried out strictly under it are exempted from trading window closure norms.",
    },
    {
        "source_doc": "sebi_insider_trading_2015",
        "question_type": "procedural",
        "instruction": "List key safeguards a listed company must build into its Code of Fair Disclosure for UPSI.",
        "response": "The company must promptly and uniformly disclose UPSI that affects price discovery, appoint a senior chief investor relations officer, and address news queries fairly. It must also ensure analysts do not receive non-public data, record investor-meeting transcripts where appropriate, and restrict internal UPSI access strictly to a need-to-know basis.",
    },
    {
        "source_doc": "sebi_insider_trading_2015",
        "question_type": "comparative",
        "instruction": "Compare the burden of proof for connected persons versus other insiders accused of insider trading.",
        "response": "When a connected person executes trades while potentially exposed to UPSI, the legal onus sits on that connected person to prove they did not possess unpublished price sensitive information. For non-connected persons, the burden flips, requiring SEBI itself to establish that the accused held UPSI at the time of trading.",
    },
    {
        "source_doc": "sebi_insider_trading_2015",
        "question_type": "comparative",
        "instruction": "Contrast permissible 'legitimate purposes' sharing of UPSI with unlawful communication or procurement.",
        "response": "Sharing or obtaining UPSI is permitted solely to advance legitimate purposes, carry out official duties, or discharge legal obligations under a board-approved policy. Any inducement, leak, or procurement falling outside those justified duties violates Regulation 3 and exposes the participants to insider trading enforcement.",
    },
    {
        "source_doc": "sebi_insider_trading_2015",
        "question_type": "comparative",
        "instruction": "Highlight how trades under an approved trading plan differ from ordinary designated-person trades.",
        "response": "Ordinary trades by designated persons must wait for an open trading window, undergo compliance pre-clearance, and respect contra-trade restrictions. Trades executed strictly pursuant to an approved trading plan bypass trading window, pre-clearance, and contra-trade constraints because the trades were locked in beforehand without exploiting UPSI.",
    },
    # ==================== 4. SEBI Portfolio Managers Regulations, 2020 ====================
    {
        "source_doc": "sebi_portfolio_managers_2020",
        "question_type": "factual",
        "instruction": "Minimum net worth a portfolio manager must maintain under Regulation 9?",
        "response": "Regulation 9 mandates that a portfolio manager maintain a minimum net worth of five crore rupees at all times. Existing registrants licensed before the 2020 regulations were given thirty-six months to reach that threshold, and it must be met independently of net-worth obligations under other SEBI rules.",
    },
    {
        "source_doc": "sebi_portfolio_managers_2020",
        "question_type": "factual",
        "instruction": "State the minimum client investment amount for portfolio management services and its key exception.",
        "response": "A portfolio manager cannot accept funds or securities valued below fifty lakh rupees from any new client or fresh investment. Accredited investors are exempt from this minimum ticket-size rule, provided the waiver is clearly disclosed in the disclosure document and agreed in the client contract.",
    },
    {
        "source_doc": "sebi_portfolio_managers_2020",
        "question_type": "factual",
        "instruction": "How long must a portfolio manager retain its books of account and regulatory records?",
        "response": "Under Regulation 29, every portfolio manager must preserve its required books of account, records, and supporting documents for a minimum period of five years. Maintaining these historical records ensures SEBI can audit client transactions, compliance adherence, and financial statements during inspections.",
    },
    {
        "source_doc": "sebi_portfolio_managers_2020",
        "question_type": "procedural",
        "instruction": "Explain how a portfolio manager is expected to maintain client-wise accounts under Regulation 30.",
        "response": "The manager must keep strictly segregated accounts for every individual client rather than commingling assets across customers. Each account must record all funds received, purchases, sales, corporate-action credits like dividends or bonuses, and any expenses debited against the portfolio.",
    },
    {
        "source_doc": "sebi_portfolio_managers_2020",
        "question_type": "procedural",
        "instruction": "Outline the custodian appointment requirement and note who is exempted from it.",
        "response": "Every portfolio manager must appoint a registered custodian to hold the securities it manages or administers on behalf of clients. However, this mandate does not apply to managers offering strictly advisory services or to Co-investment Portfolio Managers.",
    },
    {
        "source_doc": "sebi_portfolio_managers_2020",
        "question_type": "procedural",
        "instruction": "What compliance step must follow when an inspection report identifies deficiencies at a portfolio manager?",
        "response": "After the inspecting authority submits its report, the portfolio manager is obligated under Regulation 32 to take corrective steps addressing every noted deficiency. Following review and due process, the Board or Chairman may also appoint a qualified auditor or initiate enforcement actions under Intermediaries Regulations where warranted.",
    },
    {
        "source_doc": "sebi_portfolio_managers_2020",
        "question_type": "comparative",
        "instruction": "Compare a discretionary portfolio manager with a non-discretionary portfolio manager.",
        "response": "A discretionary portfolio manager holds contractual authority to choose investments and manage client securities independently without seeking approval for each trade. A non-discretionary portfolio manager lacks that independent mandate and must execute portfolio decisions strictly in line with the client's explicit instructions.",
    },
    {
        "source_doc": "sebi_portfolio_managers_2020",
        "question_type": "comparative",
        "instruction": "Contrast the regulatory status of an advisory-only portfolio manager with a standard discretionary manager regarding custody.",
        "response": "A standard discretionary portfolio manager directly controls client securities and is therefore required under Regulation 26 to appoint an external custodian for safekeeping. An advisory-only portfolio manager never takes custody or execution control over client holdings, so the regulations exempt it from appointing a custodian.",
    },
    {
        "source_doc": "sebi_portfolio_managers_2020",
        "question_type": "comparative",
        "instruction": "Juxtapose the minimum ticket size of a Portfolio Management Service against that of an Alternative Investment Fund.",
        "response": "Under the 2020 PMS Regulations, the standard minimum investment per client is fifty lakh rupees, waived only for accredited investors under proper disclosure. By contrast, an AIF sets a higher entry bar of one crore rupees for outside investors, reducing to twenty-five lakh rupees solely for employees or directors of the fund or manager.",
    },
    # ==================== 5. SEBI Investment Advisers Regulations, 2013 ====================
    {
        "source_doc": "sebi_investment_advisers_2013",
        "question_type": "factual",
        "instruction": "List the personal financial details an investment adviser must collect during client risk profiling.",
        "response": "Regulation 16 requires advisers to gather the client's age, investment objectives including horizon and purpose, income details, and existing investments or assets. Advisers must also record the client's risk appetite or tolerance alongside any outstanding liabilities or borrowing obligations before recommending investments.",
    },
    {
        "source_doc": "sebi_investment_advisers_2013",
        "question_type": "factual",
        "instruction": "Can an individual investment adviser or their immediate family also distribute investment products to the same client?",
        "response": "No—Regulation 22 expressly bars an individual investment adviser from providing distribution services altogether. Furthermore, members of that adviser's family cannot offer distribution services to any client receiving advice from the individual adviser, preventing conflicted commission-driven recommendations.",
    },
    {
        "source_doc": "sebi_investment_advisers_2013",
        "question_type": "factual",
        "instruction": "Name the core advisory records Regulation 19 compels an investment adviser to preserve.",
        "response": "An adviser must retain client KYC documentation, risk profiling and risk assessments, suitability evaluations, signed client agreements, and records of all written or oral advice given. It must also keep a dated and signed rationale backing each recommendation plus a maintained register listing all advised clients.",
    },
    {
        "source_doc": "sebi_investment_advisers_2013",
        "question_type": "procedural",
        "instruction": "Describe how an investment adviser verifies that a proposed recommendation is suitable for a client.",
        "response": "The adviser must follow a documented selection process that evaluates investments against the client's stated financial situation and investment goals. It must also confirm that it understands the product's underlying risks and ensure every recommended security matches the client's verified risk profile.",
    },
    {
        "source_doc": "sebi_investment_advisers_2013",
        "question_type": "procedural",
        "instruction": "Summarize the process for keeping client risk assessments current over time.",
        "response": "Initially, the adviser collects all six mandatory financial and personal inputs and applies a structured process to measure the client's willingness and ability to bear risk. Over the course of the advisory relationship, the adviser must periodically update that risk assessment so advice reflects evolving client circumstances.",
    },
    {
        "source_doc": "sebi_investment_advisers_2013",
        "question_type": "procedural",
        "instruction": "Explain the regulatory consequence when an inspection of an investment adviser uncovers violations.",
        "response": "SEBI may appoint an inspecting authority either on its own motion or following a complaint or intelligence received. Once the inspecting authority finishes its review and submits an inspection report, the Board reviews the findings and may take action after giving the adviser a reasonable opportunity.",
    },
    {
        "source_doc": "sebi_investment_advisers_2013",
        "question_type": "comparative",
        "instruction": "Differentiate between the segregation obligations of individual investment advisers and institutional advisers.",
        "response": "Under the updated Regulation 22, an individual investment adviser is completely prohibited from offering distribution services, and their family cannot distribute to the adviser's clients. Previously, banks, NBFCs, and corporate entities offering both services had to structurally segregate their advisory arm from distribution or execution desks.",
    },
    {
        "source_doc": "sebi_investment_advisers_2013",
        "question_type": "comparative",
        "instruction": "Compare risk profiling and suitability assessment in the investment advisory workflow.",
        "response": "Risk profiling comes first and measures the client's financial capacity and emotional willingness to accept losses using age, income, assets, liabilities, and goals. Suitability assessment applies that completed profile to specific securities, confirming each recommended product appropriately aligns with those documented needs.",
    },
    {
        "source_doc": "sebi_investment_advisers_2013",
        "question_type": "comparative",
        "instruction": "Contrast an investment adviser's client-record mandate with a portfolio manager's accounting obligation.",
        "response": "An investment adviser emphasizes recommendation integrity, preserving KYC files, risk profiles, suitability checks, client agreements, and signed rationales for written or oral advice. A portfolio manager handles client capital directly, so it centers on segregated client-wise books tracking funds, trades, dividends, bonuses, and debited expenses.",
    },
    # ==================== 6. SEBI Research Analysts Regulations, 2014 ====================
    {
        "source_doc": "sebi_research_analysts_2014",
        "question_type": "factual",
        "instruction": "What blackout window restricts a research analyst from trading in securities they recommend?",
        "response": "Under Regulation 16(2), independent analysts, part-time analysts, analysts employed by a research entity, and their associates may not trade in any security they follow or recommend during a specific window. That restriction runs from thirty days before the research report's publication until five days afterward.",
    },
    {
        "source_doc": "sebi_research_analysts_2014",
        "question_type": "factual",
        "instruction": "At what ownership threshold must a research analyst disclose holdings in a subject company?",
        "response": "A research analyst, research entity, or their associates and relatives must disclose whether they hold actual or beneficial ownership of 1 percent or more of the subject company's securities. Ownership is measured at the end of the month immediately preceding publication of the report or the public appearance.",
    },
    {
        "source_doc": "sebi_research_analysts_2014",
        "question_type": "factual",
        "instruction": "Which professional bodies' members are qualified to conduct a research analyst's annual compliance audit?",
        "response": "The annual compliance audit must be carried out by a qualified member of the Institute of Chartered Accountants of India, the Institute of Company Secretaries of India, or the Institute of Cost Accountants of India. The resulting audit report must then be submitted in the format prescribed by SEBI.",
    },
    {
        "source_doc": "sebi_research_analysts_2014",
        "question_type": "procedural",
        "instruction": "Outline how a research entity must determine and approve its analysts' annual compensation.",
        "response": "A research entity cannot tie an analyst's bonus, salary, or compensation to any specific merchant banking, investment banking, or brokerage deal. Instead, its board of directors or an appointed board committee—with no representatives from conflicted business lines—must review, document, and approve analyst pay annually.",
    },
    {
        "source_doc": "sebi_research_analysts_2014",
        "question_type": "procedural",
        "instruction": "Detail the deposit lien procedure required under Regulation 8 for research analysts.",
        "response": "Every research analyst must maintain a SEBI-specified deposit in the form and manner directed by the Board. That deposit is marked as a lien in favor of a SEBI-recognized administrative and supervisory body, making it available for utilization if the analyst fails to honor applicable obligations.",
    },
    {
        "source_doc": "sebi_research_analysts_2014",
        "question_type": "procedural",
        "instruction": "State the record-keeping duties imposed on a research analyst or research entity under Regulation 25.",
        "response": "The analyst or entity must retain every research report duly signed and dated along with the specific recommendation issued. In addition, it must preserve the documented rationale explaining how the analyst arrived at that recommendation and other prescribed supporting records for inspection.",
    },
    {
        "source_doc": "sebi_research_analysts_2014",
        "question_type": "comparative",
        "instruction": "Compare a 'public appearance' with a password-protected client webcast under the Research Analysts Regulations.",
        "response": "A public appearance covers participation in open seminars, media broadcasts, internet forums, or articles where an analyst offers securities opinions to the public and triggers disclosure duties. By contrast, a password-protected webcast or conference call restricted strictly to eligible clients is explicitly excluded from that definition.",
    },
    {
        "source_doc": "sebi_research_analysts_2014",
        "question_type": "comparative",
        "instruction": "Contrast the primary role of a research analyst with that of an investment adviser.",
        "response": "A research analyst issues general securities reports, public recommendations, and target opinions aimed at broad audiences while disclosing conflicts and observing trading blackouts. An investment adviser provides personalized advice and financial planning tailored to an individual client's verified risk profile, liabilities, and suitability assessment.",
    },
    {
        "source_doc": "sebi_research_analysts_2014",
        "question_type": "comparative",
        "instruction": "How do the pre-publication and post-publication sides of an analyst's trading restriction compare?",
        "response": "The pre-publication blackout is considerably longer, barring personal trading for thirty full days before a research report is released so analysts cannot front-run their own call. After publication, the cooldown shortens to five days, giving the market time to digest the report before personal trades resume.",
    },
]


def count_sentences(text: str) -> int:
    """Approximate sentence count by splitting on terminal punctuation."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]
    return len(parts)


def get_prefix(text: str, n_words: int = 2) -> str:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return " ".join(words[:n_words])


def load_corpus_ngrams(ngram_n: int = 12) -> Tuple[Dict[str, set], int]:
    """Load k-word n-grams from cleaned corpus to detect verbatim copying."""
    corpus_grams: Dict[str, set] = {}
    for fp in sorted(CORPUS_DIR.glob("*.txt")):
        words = re.findall(r"[a-z0-9]+", fp.read_text(encoding="utf-8").lower())
        grams = {" ".join(words[i : i + ngram_n]) for i in range(max(0, len(words) - ngram_n + 1))}
        corpus_grams[fp.stem] = grams
    return corpus_grams, ngram_n


def main() -> None:
    if len(PAIRS) < 40:
        raise SystemExit(f"Need >= 40 pairs, found {len(PAIRS)}")

    # Validate word count, sentence count, and verbatim overlap
    corpus_grams, ngram_n = load_corpus_ngrams(ngram_n=12)
    word_counts = []
    sent_counts = []
    short_failures = []
    sent_failures = []
    verbatim_hits = []

    for idx, row in enumerate(PAIRS, start=1):
        resp = row["response"].strip()
        wc = len(resp.split())
        sc = count_sentences(resp)
        word_counts.append(wc)
        sent_counts.append(sc)
        if wc < MIN_RESPONSE_WORDS:
            short_failures.append((idx, wc, row["instruction"]))
        if not (1 <= sc <= 3):
            sent_failures.append((idx, sc, row["instruction"]))

        r_words = re.findall(r"[a-z0-9]+", resp.lower())
        src_grams = corpus_grams.get(row["source_doc"], set())
        hit = None
        for i in range(max(0, len(r_words) - ngram_n + 1)):
            g = " ".join(r_words[i : i + ngram_n])
            if g in src_grams:
                hit = g
                break
        if hit:
            verbatim_hits.append((idx, row["source_doc"], hit))

    # Template diversity check (first 2 words and first 3 words)
    prefix2 = Counter(get_prefix(r["instruction"], 2) for r in PAIRS)
    prefix3 = Counter(get_prefix(r["instruction"], 3) for r in PAIRS)
    flagged_p2 = {k: v for k, v in prefix2.items() if v / len(PAIRS) > MAX_TEMPLATE_SHARE}
    flagged_p3 = {k: v for k, v in prefix3.items() if v / len(PAIRS) > MAX_TEMPLATE_SHARE}

    # Coverage checks
    by_doc = Counter(r["source_doc"] for r in PAIRS)
    by_type = Counter(r["question_type"] for r in PAIRS)

    # Save strict JSONL (instruction & response only)
    strict_rows = [{"instruction": r["instruction"], "response": r["response"]} for r in PAIRS]
    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for row in strict_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Fixed-seed 80/20 split
    rng = random.Random(SEED)
    indices = list(range(len(strict_rows)))
    rng.shuffle(indices)
    split_idx = int(len(strict_rows) * TRAIN_RATIO)
    train_rows = [strict_rows[i] for i in indices[:split_idx]]
    eval_rows = [strict_rows[i] for i in indices[split_idx:]]

    with OUT_TRAIN.open("w", encoding="utf-8") as f:
        for row in train_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with OUT_EVAL.open("w", encoding="utf-8") as f:
        for row in eval_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Save annotated version for audit transparency
    OUT_ANNOTATED.write_text(json.dumps(PAIRS, indent=2, ensure_ascii=False), encoding="utf-8")

    # Seeded spot-check of 12 random pairs
    spot_indices = sorted(rng.sample(range(len(PAIRS)), k=12))
    spot_check = [
        {
            "pair_index": i + 1,
            "source_doc": PAIRS[i]["source_doc"],
            "question_type": PAIRS[i]["question_type"],
            "response_words": len(PAIRS[i]["response"].split()),
            "instruction": PAIRS[i]["instruction"],
            "response": PAIRS[i]["response"],
        }
        for i in spot_indices
    ]

    audit = {
        "total_pairs": len(PAIRS),
        "split_seed": SEED,
        "train_count": len(train_rows),
        "eval_count": len(eval_rows),
        "avg_response_words": round(sum(word_counts) / len(word_counts), 2),
        "min_response_words": min(word_counts),
        "max_response_words": max(word_counts),
        "avg_instruction_words": round(
            sum(len(r["instruction"].split()) for r in PAIRS) / len(PAIRS), 2
        ),
        "sentence_count_distribution": dict(sorted(Counter(sent_counts).items())),
        "coverage_by_source_doc": dict(sorted(by_doc.items())),
        "coverage_by_question_type": dict(sorted(by_type.items())),
        "short_response_failures_lt_30_words": short_failures,
        "sentence_count_failures_outside_1_to_3": sent_failures,
        "top_10_two_word_prefixes": prefix2.most_common(10),
        "flagged_two_word_prefixes_gt_20pct": flagged_p2,
        "flagged_three_word_prefixes_gt_20pct": flagged_p3,
        "verbatim_12gram_hits": verbatim_hits,
        "spot_check_12_pairs": spot_check,
        "all_gates_passed": (
            len(PAIRS) >= 40
            and len(short_failures) == 0
            and len(sent_failures) == 0
            and len(flagged_p2) == 0
            and len(flagged_p3) == 0
            and len(verbatim_hits) == 0
            and len(by_doc) == 6
            and set(by_type.keys()) == {"factual", "procedural", "comparative"}
        ),
    }
    OUT_AUDIT.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print summary
    print("=== Instruction Dataset Audit Report ===")
    print(f"Total pairs       : {audit['total_pairs']} (80/20 split, seed={SEED} -> {len(train_rows)} train / {len(eval_rows)} eval)")
    print(f"Response words    : avg={audit['avg_response_words']}, min={audit['min_response_words']}, max={audit['max_response_words']}")
    print(f"Instruction words : avg={audit['avg_instruction_words']}")
    print(f"Sentence counts   : {audit['sentence_count_distribution']}")
    print(f"By source doc     : {audit['coverage_by_source_doc']}")
    print(f"By question type  : {audit['coverage_by_question_type']}")
    print(f"<30 word failures : {len(short_failures)}")
    print(f"Sentence failures : {len(sent_failures)}")
    print(f"Top 2-word stems  : {prefix2.most_common(6)}")
    print(f"Templates >20%    : 2-word={flagged_p2}, 3-word={flagged_p3}")
    print(f"Verbatim 12-grams : {len(verbatim_hits)}")
    if verbatim_hits:
        for h in verbatim_hits:
            print("  HIT:", h)
    print(f"ALL GATES PASSED  : {audit['all_gates_passed']}")

    if not audit["all_gates_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
