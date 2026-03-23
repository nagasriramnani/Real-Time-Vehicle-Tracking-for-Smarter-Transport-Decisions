# Real-Time Vehicle Tracking for Smarter Transport Decisions
### A Novel Multi-Stack Research Strategy — PhD Research Proposal

| | |
|---|---|
| **Applicant** | Naga Sri Ram Kochetti · nagasriramkochetti@gmail.com |
| **Proposed Supervisor** | Dr Hing Yan Tong, Aston University |
| **Institution** | Aston University — ACAIRA Research Centre |
| **Date** | March 2026 |

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Research Problem & Motivation](#2-research-problem--motivation)
3. [State of the Art — Technology Deep Dive](#3-state-of-the-art--technology-deep-dive)
4. [The Proposed Innovation Stack](#4-the-proposed-innovation-stack)
5. [Proposed 3-Year Research Roadmap](#5-proposed-3-year-research-roadmap)
6. [Technology Stack & Tools](#6-technology-stack--tools)
7. [Candidate's Unique Fit](#7-candidates-unique-fit)
8. [Expected Contributions & Impact](#8-expected-contributions--impact)
9. [Conclusion](#9-conclusion)

---

## 1. Executive Summary

This document presents a comprehensive research strategy for a PhD programme at Aston University, focused on real-time vehicle tracking and intelligent transport decision-making. The proposed research addresses a critical gap in the transport AI landscape: while millions of vehicles now generate continuous telemetry data at sub-second resolution, the analytical frameworks to transform this data into actionable, privacy-compliant, and causally grounded transport decisions remain fragmented and insufficient.

The research introduces a novel **multi-stack innovation architecture** that unifies five cutting-edge pillars:
- Privacy-first federated multi-agent reinforcement learning (MARL) with formal differential privacy guarantees
- LLM-augmented traffic agent coordination
- Generative world models for rare scenario simulation
- Causal MARL for counterfactual reward shaping
- Edge-native deployment with compressed spatio-temporal graph neural networks

**No existing work in the literature combines these pillars into a single coherent framework for urban transport optimisation.**

The candidate, Naga Sri Ram Kochetti, brings uniquely aligned expertise to this programme. His MSc dissertation on *Digital Twin Simulation for Autonomous Driving Safety* demonstrated a **+22% improvement in collision avoidance** using a novel D2RL architecture — work that directly extends into the federated multi-agent setting proposed here. His professional experience building governance-compliant ML pipelines at the UK Department for Work & Pensions, combined with hands-on expertise in multi-agent systems, LangGraph-based agent orchestration, and edge inference optimisation, positions him as an ideal candidate for this interdisciplinary programme.

Aligned with Aston's ACAIRA research centre, Dr Hing Yan Tong's transport expertise, and Dr Maria Chli's deployed MARL work with Coventry City Council, this research targets real-world deployment through the Mobito partnership (8M+ tracked vehicles). The three-year roadmap delivers **3–4 publications** at top venues (AAMAS, ITSC, Transportation Research Part C), an open-source privacy-preserving transport MARL toolkit, and a live deployment trial with Coventry City Council — bridging the gap between academic innovation and tangible societal impact in UK transport infrastructure.

---

## 2. Research Problem & Motivation

### 2.1 The Data Deluge Without Intelligence

The transport sector is undergoing a data revolution of unprecedented scale. Mobito, one of the key industry partners in this research, currently tracks over **8 million vehicles** across multiple countries with **1-second GPS resolution**, capturing driving events including acceleration, braking, cornering, and speed profiles. At this resolution, a single day's data from one metropolitan area can exceed several terabytes. Globally, connected vehicle data is projected to reach the exabyte scale annually by 2028.

Yet despite this extraordinary data availability, the vast majority of transport planning and traffic management models remain fundamentally **static and reactive** — relying on historical averages, fixed-cycle signal control, and manual intervention for incident response.

This creates a paradox: we have more real-time vehicle data than at any point in history, yet urban transport systems continue to operate with models designed for a pre-digital era. Traffic signal timings are often calibrated using decade-old traffic counts. Route guidance systems optimise for individual journeys without considering system-wide effects. Infrastructure investment decisions rely on periodic surveys rather than continuous monitoring. The potential for real-time, data-driven transport optimisation remains largely unrealised.

### 2.2 The Multi-Dimensional Gap

Current approaches in transport AI fail to address the problem holistically. The research literature reveals a fragmented landscape where individual components are studied in isolation:

- **Real-time multi-source data integration** — Most studies use single-source data (loop detectors OR GPS traces OR camera feeds). Integrating heterogeneous data streams — probe vehicle trajectories, weather APIs, infrastructure sensor networks, event calendars, and road condition reports — into a unified real-time analytics pipeline remains an open engineering and algorithmic challenge.

- **Privacy compliance at scale** — Vehicle tracking data is inherently personal under GDPR and the UK Data Protection Act 2018. Current approaches either ignore privacy (rendering them non-deployable in the UK/EU) or apply simplistic anonymisation that degrades data utility. No existing framework provides formal differential privacy guarantees while maintaining the fine-grained resolution needed for effective traffic management.

- **Autonomous multi-agent coordination** — While MARL has shown promise for traffic signal control, existing approaches treat intersections as isolated agents or use simplified communication protocols. Real urban networks require agents that reason about context, negotiate priorities, and adapt to dynamic conditions — capabilities that current MARL architectures lack.

- **Dynamic environmental factors** — Weather, special events, construction, and infrastructure failures create non-stationary conditions that static models cannot handle. Rare but high-impact events (floods, major accidents, stadium events) are precisely the scenarios where intelligent management is most needed, yet training data for these scenarios is inherently scarce.

### 2.3 Real-World Demand: The Coventry Precedent

The feasibility and urgency of this research is demonstrated by Dr Maria Chli's existing MARL deployment with Coventry City Council, which received BBC News coverage for its impact on reducing congestion through intelligent signal control. This deployment proves that:
- (a) local authorities are actively seeking AI-driven transport solutions
- (b) MARL approaches can transition from simulation to real-world deployment
- (c) there exists a clear pathway from academic research to policy implementation

However, the current deployment addresses only signal control at individual intersections — it does not incorporate privacy-preserving vehicle tracking data, dynamic environmental adaptation, causal reasoning, or the edge-native inference capabilities that this research proposes to develop.

### 2.4 Core Research Objectives

This PhD addresses three core objectives derived from the project brief, each of which current literature fails to meet comprehensively:

- **Objective 1:** Develop privacy-compliant methods for integrating real-time multi-source vehicle tracking data into actionable transport intelligence — with formal (ε, δ)-differential privacy guarantees satisfying GDPR Article 5.

- **Objective 2:** Design and deploy multi-agent AI systems that coordinate across urban transport networks, incorporating dynamic environmental factors (weather, events, infrastructure state) through causal reasoning rather than correlation.

- **Objective 3:** Validate the approach through real-world deployment with Coventry City Council and Mobito data, demonstrating measurable improvements in safety, efficiency, fairness, and privacy compliance.

---

## 3. State of the Art — Technology Deep Dive

This section provides a comprehensive analysis of the six technology domains underpinning the proposed research. Each subsection identifies the frontier of current knowledge and the specific gaps this PhD aims to address.

### 3.1 Multi-Agent Reinforcement Learning for Traffic

Multi-agent reinforcement learning has emerged as the most promising paradigm for adaptive traffic signal control, moving beyond fixed-cycle and actuated methods toward fully decentralised, learning-based coordination.

**MAPPO-LCE (NeurIPS 2025)** represents the current state of the art in constrained MARL for traffic signal control. This framework introduces a Lagrange Cost Estimator that enables agents to satisfy real-world operational constraints — GreenTime (minimum/maximum phase durations), GreenSkip (allowing phases to be skipped when demand is absent), and PhaseSkip (dynamic phase sequence adaptation). MAPPO-LCE is the first approach to integrate all three constraint types simultaneously, achieving a **12–18% reduction in average wait times** compared to unconstrained MAPPO while maintaining full constraint satisfaction. However, it does not address privacy in data sharing between intersections or incorporate non-traffic contextual information (weather, events).

**FedFair-Traffic (arXiv, November 2025)** tackles the fairness and privacy dimensions simultaneously through a novel three-objective joint optimisation: traffic efficiency (minimising total travel time), fairness (measured via Gini coefficient across routes), and differential privacy (formal ε-DP guarantees). Using GNN-based agents with federated aggregation, FedFair-Traffic achieves a **7% travel time reduction while improving fairness by 73%** compared to baseline MARL approaches. This work is the closest to the privacy-fairness requirements of our research, but lacks causal reasoning and edge deployment considerations.

**Scalable MARL for Adaptive Routing (ScienceDirect, 2025)** demonstrates that MARL approaches can outperform traditional adaptive methods (SCOOT, SCATS) in large-scale networks with 100+ intersections, achieving **15–22% improvements in network throughput**. This work validates the scalability thesis of MARL but uses centralised training with decentralised execution (CTDE), which requires sharing raw state observations during training — a privacy concern this research addresses.

### 3.2 Foundation Models for Trajectory & Traffic

The application of foundation models to transport represents a paradigm shift from task-specific models to general-purpose architectures capable of transfer learning across traffic scenarios.

**Waymo World Model (February 2026)**, built on the Genie 3 architecture, represents the most advanced generative model for autonomous driving simulation. It produces photorealistic lidar and camera simulation with language-controllable scene generation, enabling the creation of long-tail scenarios (rare events, edge cases) that are difficult or impossible to capture in real-world data collection. The model supports controllable weather, traffic density, and pedestrian behaviour modification through natural language prompts. While designed for autonomous vehicle validation, the underlying generative architecture has direct applicability to urban traffic simulation — an adaptation this research proposes in Pillar 3.

**Large Foundation Models for Trajectory Prediction (arXiv, September 2025)** surveys the emerging field of LLM and multimodal LLM (MLLM) applications for trajectory prediction. Key innovations include trajectory-language mapping (converting spatial trajectories into tokenised sequences compatible with language model architectures) and multimodal fusion (combining visual scene context with trajectory history). Results show **8–15% improvement** over specialised trajectory prediction models on the nuScenes and Argoverse 2 benchmarks.

**Google Mobility AI (April 2025)** introduces self-supervised geospatial embeddings for movement pattern understanding — learning representations of mobility without labelled data. Combined with RAG-enhanced transport predictions, this approach achieves state-of-the-art performance on urban mobility prediction across 12 major cities. The geospatial embedding approach is directly relevant to encoding Mobito vehicle trajectory data in a privacy-preserving manner.

**Trajectory-Powered Foundation Model of Mobility (ACM, November 2024)** demonstrates that a single foundation model trained on large-scale human mobility trajectories can generalise across multiple downstream tasks — including traffic flow prediction, origin-destination estimation, and travel time prediction — without task-specific fine-tuning.

### 3.3 Privacy-Preserving & Federated Learning

Privacy is not merely a desirable property but a legal requirement for any system processing vehicle tracking data in the UK and EU.

**FedGDAN — Federated Graph Diffusion Attention Network (Nature, 2025)** addresses preserving the topological structure of road networks across federated nodes while maintaining privacy. FedGDAN uses a graph diffusion attention mechanism that captures multi-hop dependencies in traffic flow without sharing raw node-level data. Critically, it handles Non-IID data distributions across transport nodes, achieving convergence within **40 communication rounds** compared to 120+ for standard FedAvg.

**MPC + Homomorphic Encryption in Automotive (arXiv, August 2025)** demonstrates that exact computation over sensitive vehicle data is feasible without sharing raw trajectories. Using a combination of multi-party computation (MPC) and homomorphic encryption (HE), this work enables fleet-wide analytics with cryptographic guarantees. The **computational overhead has been reduced to 3.2× compared to plaintext computation**, making real-time applications feasible for the first time. This provides the cryptographic foundation for Pillar 1 of our innovation stack.

**Blockchain-Based Federated Learning for IoV (ScienceDirect, 2025)** proposes decentralised aggregation for Internet of Vehicles applications, replacing the centralised aggregation server with blockchain consensus. This architecture is inherently DoS-resistant and provides auditability of model updates — properties valuable for government deployment scenarios.

### 3.4 Digital Twins for Urban Transport

Digital twins represent the convergence of simulation, real-time data, and AI — creating live, synchronised virtual replicas of physical transport networks.

**Unity-Based Urban Traffic Digital Twin (Nature, November 2025)** achieves **sub-meter spatial accuracy** through BIM-GIS fusion, integrating Google Maps data with CityEngine procedural modelling and real-time IoT sensor streams. The platform supports real-time simulation of 50,000+ vehicles with physics-based vehicle dynamics, weather effects, and signal control — providing a high-fidelity environment for testing MARL policies before real-world deployment.

**Singapore LTA Digital Twin** represents the most advanced national-scale transport digital twin in production, incorporating 100,000+ IoT sensors. A hybrid LSTM-Transformer architecture provides **15-minute traffic prediction with less than 8% error**, enabling proactive rather than reactive traffic management.

**Co-evolutionary Digital Twin (CoEDT, 2024)** introduces a conceptual framework for transitioning digital twins from static reproduction (mirroring the current state) to **dynamic symbiosis** (the digital twin and physical system co-evolve, with the twin actively influencing physical decisions). This philosophy aligns directly with our research vision: the proposed system should not merely monitor traffic but actively optimise it through closed-loop MARL policy deployment.

### 3.5 Spatio-Temporal Graph Neural Networks

Road networks are inherently graph-structured, making graph neural networks a natural representation for traffic prediction and control.

**6G-Conditioned ST-GNNs (Nature, January 2026)** — using Diffusion Convolutional Recurrent Neural Networks (DCRNN) — achieves approximately **24ms inference latency** for freeway traffic forecasting, fast enough for real-time signal control decisions. This is directly relevant to Pillar 5: demonstrating that edge-deployed GNNs can operate effectively without requiring next-generation connectivity.

**STGCN on Dublin Data** demonstrates the Spatio-Temporal Graph Convolutional Network architecture for traffic flow prediction in a European urban context. STGCN achieves **15–20% lower prediction error** than LSTM baselines while requiring **40% fewer parameters** — a critical advantage for edge deployment where model size is constrained.

### 3.6 LLM-Powered Multi-Agent Autonomous Systems

The integration of large language models with multi-agent systems represents the newest frontier in transport AI, enabling agents that can reason about context, communicate in natural language, and adapt to novel situations without retraining.

**Multi-Agent ADS with LLMs (arXiv, 2025)** proposes a framework where autonomous driving agents communicate via V2X protocols using LLM-generated natural language messages. Agents adaptively adjust communication protocols, negotiate priorities for lane merging and roundabout navigation, and resolve conflicts through structured dialogue. Results show a **25% improvement in coordination efficiency** compared to rule-based V2X protocols. This paradigm is central to Pillar 2 of the proposed innovation stack.

**Generative AI in Transportation Planning Survey (arXiv, March 2025)** provides a comprehensive overview of how generative AI techniques are transforming transport planning. Key findings: RAG-enhanced predictions improve accuracy by **10–20%** over direct prediction; Graph-RAG for route planning enables context-aware routing; and causal reasoning capabilities of LLMs offer a path toward explainable transport decisions.

**Causal AI for Transport Policy (2025–2026)** is an emerging research direction that applies counterfactual simulation to infrastructure investment decisions. Rather than asking *'what traffic patterns correlate with congestion?'*, causal approaches ask *'if we had built a bypass, would congestion have been reduced?'* This counterfactual reasoning is essential for policy decisions but absent from current MARL frameworks — a gap directly addressed by Pillar 4 of our innovation stack.

---

## 4. The Proposed Innovation Stack

This section presents the five innovation pillars that constitute the novel contribution of this PhD. While each pillar draws on existing work (reviewed in Section 3), **no existing research combines all five into a unified framework for urban transport optimisation**. This integration is the core novelty of the proposed research.

---

### PILLAR 1 — Privacy-First Federated MARL with Formal Guarantees

**Architecture:** Federated D2RL (extending the candidate's existing D2RL expertise from his MSc dissertation) combined with differential privacy (ε-DP) and Homomorphic Encryption for gradient aggregation. Each intersection operates as an independent D2RL agent that trains locally on privacy-sensitive vehicle tracking data. Model updates are aggregated federatedly using the FedGDAN graph diffusion attention mechanism, with calibrated Gaussian noise injection satisfying (ε, δ)-differential privacy at each communication round.

**Novelty:** The D2RL architecture introduces dense skip connections that enable richer gradient flow — a property the candidate demonstrated improves learning efficiency by **22%** in autonomous driving scenarios (MSc dissertation, 30,000+ training episodes). **No existing paper combines D2RL skip connections with federated learning privacy guarantees for vehicle tracking at city scale.** The homomorphic encryption layer (implemented via TenSEAL) ensures that even the aggregation server cannot reconstruct individual agent updates.

**Output:** A deployable framework satisfying GDPR Article 5 (data minimisation, purpose limitation, storage limitation) by design — not as a post-hoc patch. Formal privacy budget accounting enables transparent reporting to data protection officers, critical for Coventry City Council deployment.

---

### PILLAR 2 — LLM-Augmented Traffic Agent Coordination

**Architecture:** Each intersection MARL agent is augmented with a fine-tuned traffic LLM that serves as a *'reasoning backbone'*. The LLM interprets contextual information — weather conditions, scheduled events, infrastructure status, historical patterns — and translates this into structured policy modifications via natural language protocols. Agent-to-agent coordination occurs through language-based negotiation (extending the Multi-Agent ADS with LLMs framework from arXiv 2025), enabling dynamic priority allocation, emergency vehicle preemption, and event-responsive signal plans.

**Novelty:** This bridges Dr Chli's existing deployed MARL system (which uses hand-coded reward functions and fixed communication protocols) with the emerging LLM-agent architecture paradigm. The fine-tuned traffic LLM enables **zero-shot adaptation to novel scenarios** — an agent encountering a previously unseen event type (e.g., a protest march) can reason about appropriate traffic management responses by analogy to similar events in its training corpus, rather than requiring explicit retraining.

**Implementation:** Built using LangGraph (the candidate's existing expertise) for orchestrating multi-agent LLM interactions, with GPT-4o or a fine-tuned open-source transport LLM as the reasoning engine. RAG retrieval over historical incident reports and traffic management plans provides grounded context for decision-making.

---

### PILLAR 3 — Generative World Model for Rare Transport Scenarios

**Architecture:** Adapt the Waymo World Model approach (Genie 3-based generative architecture) for UK urban transport simulation. The model generates synthetic vehicle trajectory data equivalent to Mobito probe data for rare events — floods, major accidents, stadium events, road closures, extreme weather — that real data cannot cover at sufficient volume for robust MARL training.

**Novelty:** This represents **the first application of generative world models to Mobito-style probe vehicle data for city council deployment**. While Waymo's model generates visual driving scenarios for AV validation, our adaptation generates structured trajectory data (GPS coordinates, speeds, events) that directly feeds MARL training. Language-controllable scenario generation (e.g., *'generate a 100-year flood event affecting the A45 corridor during evening rush hour'*) enables systematic stress-testing of policies against scenarios that may not have occurred in the historical record.

**Impact:** Addresses the fundamental long-tail problem in transport safety — rare events cause disproportionate harm but are underrepresented in training data. Synthetic data augmentation ensures MARL policies are robust to extreme conditions, not merely optimised for average-day performance.

---

### PILLAR 4 — Causal MARL: Moving Beyond Correlation

**Architecture:** Integrate causal inference (do-calculus and structural causal models) into the MARL reward design. Instead of correlation-based reward shaping, the framework designs counterfactual reward signals:

> *"If this vehicle had taken route X instead of route Y, would network-wide congestion have been reduced by more than 5%?"*

The causal graph is learned from observational data using the DoWhy and CausalNex libraries, and counterfactual queries are evaluated using structural equation models.

**Novelty:** Causal RL for transport is explicitly identified as an **open research problem** in the Generative AI in Transportation Planning survey (arXiv, March 2025). Current MARL reward functions for traffic control are purely correlational — they reward agents for low queue lengths without distinguishing whether the agent's action *caused* the reduction or whether external factors (e.g., natural demand fluctuation) were responsible. Causal reward shaping produces more robust and transferable policies.

**Impact:** Aligns directly with the explainability requirements for government deployment. Coventry City Council and policymakers need to understand *why* the system recommends a particular action, not just that the action improved a metric. Causal models provide this explanatory power natively, enabling evidence-based policy briefs that articulate the causal chain from intervention to outcome.

---

### PILLAR 5 — Edge-Native Deployment with ST-GNN Compression

**Architecture:** Design compressed spatio-temporal GNN inference models (<50ms latency) deployable at roadside edge nodes rather than cloud-dependent infrastructure. The compression pipeline uses ONNX export, TensorRT quantisation (INT8), and knowledge distillation from the full-precision DCRNN model to a lightweight student model optimised for edge hardware (NVIDIA Jetson or equivalent). FastAPI microservices expose inference endpoints at each edge node, enabling real-time coordination even in connectivity-challenged scenarios.

**Novelty:** This bridges the gap between the 6G-conditioned ST-GNN research (Nature, January 2026), which assumes next-generation connectivity, and the **practical deployment constraints of UK urban infrastructure today**. By demonstrating that compressed GNNs can achieve competitive accuracy at sub-50ms latency on current-generation edge hardware, this pillar makes the entire innovation stack deployable now — not contingent on future infrastructure upgrades.

**Relevance:** The candidate's demonstrated expertise in edge inference — specifically the Human Action Prediction system achieving 92% accuracy at <100ms latency using 3D-CNN + LSTM — provides direct transferable skills for this pillar.

---

## 5. Proposed 3-Year Research Roadmap

The research is structured in three phases, each building on the outputs of the previous phase. The roadmap is designed to produce publishable outputs at each stage while progressively building toward the full integrated system.

```
Start ──────────────────────────────────────────────────────────────► Completion

  YEAR 1 (Foundation)          YEAR 2 (Core Dev)          YEAR 3 (Deployment)
  ┌─────────────────────┐      ┌─────────────────────┐    ┌─────────────────────┐
  │ • Privacy ETL        │ ──► │ • LLM-MARL System   │ ─►│ • Edge Deployment   │
  │   Pipeline           │      │ • Causal Reward      │    │ • Coventry Live     │
  │ • Federated Arch.    │      │   Shaping            │    │   Trial             │
  │ • Baseline D2RL      │      │ • World Model Gen.   │    │ • PhD Thesis        │
  ├─────────────────────┤      ├─────────────────────┤    ├─────────────────────┤
  │ 📄 ITSC / TRA Paper  │      │ 📄 TRC/JAIR + AAMAS  │    │ 📄 Nature Cities/TRC │
  └─────────────────────┘      └─────────────────────┘    └─────────────────────┘
```

### 5.1 Year 1: Data Infrastructure & Privacy Framework

The first year establishes the foundational data infrastructure and privacy architecture upon which all subsequent innovation depends.

- **Mobito Data Pipeline Onboarding:** Establish secure data access to Mobito's vehicle tracking API. Build a privacy-compliant ETL pipeline using Apache Kafka for real-time stream ingestion, AWS S3 for storage, and a GDPR-by-design processing framework (data minimisation, pseudonymisation at ingestion, automated retention policies). Integrate supplementary data sources: Met Office weather API, National Highways traffic data, Coventry City Council event calendars.

- **Federated Data Sharing Architecture:** Implement the federated learning infrastructure using PySyft, with differential privacy (OpenDP library) applied at the data and gradient levels. Establish formal privacy budgets (ε-accounting) and demonstrate compliance with GDPR Article 5 through technical documentation and Data Protection Impact Assessment (DPIA).

- **Baseline MARL Model:** Extend the candidate's D2RL architecture from single-agent autonomous driving (MSc dissertation) to multi-intersection traffic signal control. Deploy on SUMO simulator with Coventry road network. Establish baseline performance metrics (average travel time, queue length, throughput, fairness Gini coefficient).

> **Deliverable:** Conference paper at ITSC (IEEE Intelligent Transportation Systems Conference) or TRA (Transport Research Arena) on privacy-compliant multi-source data fusion for urban traffic management.

### 5.2 Year 2: Core AI Architecture Development

The second year develops the three core AI innovations (Pillars 2–4) and integrates them into a unified system deployed on Coventry's simulation infrastructure.

- **LLM-Augmented MARL System (Pillar 2):** Build the LangGraph-based multi-agent coordination framework. Fine-tune a transport-domain LLM on historical traffic management decisions, incident reports, and signal timing plans. Implement natural language inter-agent communication protocols. Integrate weather and event context through RAG retrieval over structured knowledge bases.

- **Causal Reward Shaping (Pillar 4):** Learn structural causal models from Mobito observational data using DoWhy and CausalNex. Design counterfactual reward functions that evaluate *'what would have happened'* under alternative agent actions. Integrate causal rewards into the D2RL training loop. Validate through ablation studies comparing correlation-based vs. causal reward shaping.

- **Generative World Model (Pillar 3):** Develop the rare scenario generation pipeline. Train a conditional generative model on Mobito trajectory data, conditioned on event type, weather, and time of day. Generate synthetic training episodes for floods, major accidents, and large events. Validate realism through distributional similarity metrics against real rare-event data.

- **Coventry Simulator Deployment:** Deploy the integrated system on Dr Chli's existing Coventry City Council simulation infrastructure. Run comparative evaluations against the current deployed MARL system.

> **Deliverables:** Journal paper in Transportation Research Part C or JAIR on causal MARL for transport; conference paper at AAMAS on LLM-augmented traffic agent coordination.

### 5.3 Year 3: Real-World Deployment & Evaluation

The final year focuses on edge deployment, real-world evaluation, and comprehensive documentation of the research contributions.

- **Edge-Optimised Inference (Pillar 5):** Implement the ST-GNN compression pipeline (ONNX export, TensorRT INT8 quantisation, knowledge distillation). Deploy compressed models on edge hardware. Validate sub-50ms inference latency and benchmark accuracy degradation against full-precision models. Build FastAPI microservices for production edge deployment.

- **Coventry City Council Live Trial:** Conduct a real-world deployment trial with live Mobito data streams on selected Coventry corridors. Operate in shadow mode (recommendations generated but not actuated) for safety validation, then transition to active control on consenting test corridors. Collect metrics over a 3–6 month trial period.

- **Formal Evaluation:** Evaluate across four dimensions:
  1. **Safety** — reduction in predicted conflict points and near-miss events
  2. **Efficiency** — average travel time, throughput, fuel consumption proxy
  3. **Fairness** — Gini coefficient of delay distribution across routes and demographics
  4. **Privacy** — formal ε-DP accounting, DPIA compliance verification

> **Deliverables:** PhD thesis; high-impact journal paper targeting Nature Cities or Transportation Research Part C; open-source toolkit release; policy brief for UK government / Mobito industry use.

---

## 6. Technology Stack & Tools

All tools are open-source or available through academic licensing, except where noted.

| Layer | Technology |
|---|---|
| **Data Ingestion** | Mobito API, Apache Kafka, AWS S3, Met Office API |
| **Privacy Layer** | OpenDP library, PySyft (federated learning), TenSEAL (homomorphic encryption) |
| **Graph Modelling** | PyTorch Geometric (PyG), DGL, DCRNN architectures |
| **MARL Framework** | RLlib, MAPPO, custom D2RL extensions (from MSc work) |
| **LLM Integration** | LangGraph, GPT-4o / fine-tuned transport LLM, RAG pipeline |
| **Simulation** | SUMO, Unity Digital Twin, custom highway-env extensions |
| **Causal Modelling** | DoWhy, CausalNex, pyAgrum (Bayesian networks) |
| **Edge Deployment** | ONNX, TensorRT (INT8), FastAPI microservices |
| **Cloud Infrastructure** | AWS (SageMaker, Lambda) + Azure (DWP-aligned governance) |
| **Evaluation** | SUMO benchmarks, Coventry City Council live trial metrics |

---

## 7. Candidate's Unique Fit

This section maps the candidate's specific experience, skills, and demonstrated achievements to each dimension of the PhD programme requirements. The alignment is not generic — each capability has a direct, traceable application to the proposed research.

| Candidate Experience | PhD Application | Innovation Pillar |
|---|---|---|
| **MSc Dissertation: D2RL for Autonomous Driving Safety** — 30,000+ episodes, +22% collision avoidance, PPO/A2C comparison | Directly extends D2RL architecture from single-agent AV to multi-agent federated traffic control. Skip connection design proven effective for complex RL tasks. | Pillar 1: Federated D2RL |
| **DWP Data & AI Support Associate** — Azure, Databricks, governance-compliant ML pipelines at national scale | Expertise in building data infrastructure that satisfies government-grade governance, security, and audit requirements — directly applicable to GDPR-compliant Mobito pipeline. | Pillars 1, 5: Privacy & Deployment |
| **QueenAI Multi-Agent System** — Ant-colony inspired, multi-agent orchestration with emergent coordination | Demonstrates ability to design and implement multi-agent systems with decentralised coordination — the core paradigm of the proposed MARL architecture. | Pillars 1, 2: MARL & Coordination |
| **LangGraph + RAG Systems** — Multi-agent LLM orchestration, retrieval-augmented generation | Directly implements the LLM-augmented agent coordination architecture. LangGraph provides the orchestration backbone for Pillar 2. | Pillar 2: LLM-Augmented MARL |
| **Wastewater Hybrid-AI** — SCADA integration, time-series analysis, drift detection on IoT sensor data | Analogous to processing IoT sensor data from vehicle tracking and roadside infrastructure. Drift detection experience applies to non-stationary traffic patterns. | Pillar 3: World Model |
| **Human Action Prediction** — 3D-CNN + LSTM, 92% accuracy, <100ms inference latency | Edge inference optimisation expertise directly transfers to ST-GNN compression and sub-50ms roadside deployment requirements. | Pillar 5: Edge Deployment |
| **Certifications: Azure Enterprise Data Analyst, AWS Data Specialty** | Cloud deployment capability across both major platforms. Enables dual AWS (research) + Azure (DWP-aligned governance) infrastructure. | All Pillars: Cloud Infrastructure |

Beyond technical alignment, the candidate brings a distinctive research philosophy: a commitment to building systems that work in the **real world, not just in simulation**. Every project listed above — from the D2RL autonomous driving work to the DWP data pipelines to the wastewater IoT system — has been designed with deployment constraints (latency, governance, reliability) as first-class requirements.

The candidate's GitHub project on reinforcement learning for autonomous vehicle safety (**22 stars**) further demonstrates the ability to produce research-quality code that the community engages with — a valuable signal for the open-source toolkit deliverable proposed in Section 8.

---

## 8. Expected Contributions & Impact

### 8.1 Academic Contributions

The research targets 3–4 publications at top venues across the three-year programme:

| Venue | Topic | Year |
|---|---|---|
| **ITSC / TRA** | Privacy-compliant multi-source data fusion for urban traffic management | Year 1 |
| **AAMAS** | LLM-augmented multi-agent traffic coordination with natural language protocols | Year 2 |
| **TRC / JAIR** | Causal MARL for transport: counterfactual reward shaping and policy explainability | Year 2 |
| **Nature Cities / TRC** | Full system evaluation: real-world deployment with Coventry City Council | Year 3 |

### 8.2 Open-Source Toolkit

A primary deliverable is an open-source Python toolkit for privacy-preserving transport MARL. The toolkit will include:
- (a) the federated D2RL training framework with differential privacy integration
- (b) the causal reward shaping module with DoWhy/CausalNex wrappers
- (c) the ST-GNN compression pipeline for edge deployment
- (d) reference implementations for SUMO integration

Released under MIT licence on GitHub, this toolkit enables other researchers and transport authorities to build on the research without reproducing the infrastructure from scratch.

### 8.3 Real-World Deployment Evidence

The Coventry City Council live trial provides what few PhD programmes achieve: **real-world deployment evidence with measurable impact on actual transport networks**. The trial metrics (safety, efficiency, fairness, privacy compliance) create an evidence base for scaling the approach to other UK cities and for informing national transport policy.

### 8.4 Policy Impact

The research will produce a policy brief for UK government stakeholders and the Mobito industry partnership, translating technical findings into actionable recommendations for:
- (a) data governance frameworks for vehicle tracking data
- (b) AI deployment standards for traffic management
- (c) privacy compliance architectures suitable for local authority adoption
- (d) cost-benefit analysis of MARL-based traffic optimisation versus traditional methods

---

## 9. Conclusion

This research strategy proposes a transformative approach to real-time vehicle tracking and intelligent transport decision-making — one that unifies privacy-preserving federated learning, multi-agent reinforcement learning with causal reasoning, LLM-augmented coordination, generative world models, and edge-native deployment into a single coherent framework. The research is ambitious in scope but grounded in practical deployment: every innovation pillar is designed with the Coventry City Council live trial as the validation target.

Aston University provides the ideal environment for this research. The ACAIRA Research Centre's commitment to artificial intelligence and its applications, Dr Hing Yan Tong's expertise in transport systems and vehicle emissions monitoring, and Dr Maria Chli's pioneering work deploying MARL systems with Coventry City Council create a supervisory team with unmatched depth in both the AI and transport dimensions of this interdisciplinary programme. The Mobito partnership provides data access at a scale that few academic programmes can offer — **8 million+ vehicles with 1-second resolution** — ensuring the research operates on realistic data from day one.

The candidate brings not theoretical interest but demonstrated capability: a D2RL architecture that improved collision avoidance by 22%, multi-agent systems that coordinate through emergent behaviour, LLM-powered agent orchestration using LangGraph, edge inference systems meeting sub-100ms latency requirements, and governance-compliant data pipelines operating at national scale within the UK government. This is not a candidate who will spend the first year learning the tools — this is a candidate ready to innovate from the outset.

The societal stakes are clear. UK urban transport faces compounding challenges — **congestion costs the UK economy an estimated £7.9 billion annually**, road traffic accidents claim over 1,500 lives per year, and transport is the largest sectoral contributor to UK greenhouse gas emissions. Intelligent, privacy-respecting, causally grounded transport management is not an academic exercise — it is an urgent public need. This PhD programme aims to deliver tangible progress toward meeting that need.

---

*Prepared by Naga Sri Ram Kochetti — March 2026*

---

## Key References

| Paper | Venue | Year |
|---|---|---|
| MAPPO-LCE: Constrained MARL for Adaptive Traffic Signal Control | NeurIPS | 2025 |
| FedFair-Traffic: Privacy-Preserving Federated Learning for Urban Traffic | arXiv | 2025 |
| Scalable and Reliable Multi-Agent RL for Traffic | ScienceDirect | 2025 |
| Waymo World Model (Genie 3-based generative simulation) | Waymo Blog | 2026 |
| Large Foundation Models for Trajectory Prediction — Survey | arXiv | 2025 |
| Google Mobility AI — Geospatial Self-Supervised Embeddings | Google Research | 2025 |
| Trajectory-Powered Foundation Model of Mobility | ACM | 2024 |
| FedGDAN: Federated Graph Diffusion Attention Network | Nature | 2025 |
| MPC + Homomorphic Encryption in Automotive — Survey | arXiv | 2025 |
| Blockchain-Based Federated Learning for IoV | ScienceDirect | 2025 |
| Unity-Based Urban Traffic Digital Twin | Nature | 2025 |
| 6G-Conditioned Spatio-Temporal GNNs for Real-Time Forecasting | Nature | 2026 |
| Multi-Agent ADS with LLMs | arXiv | 2025 |
| Generative AI in Transportation Planning — Survey | arXiv | 2025 |
| D2RL: Deep Dense Architectures in Reinforcement Learning | arXiv | 2020 |
