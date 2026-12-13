You are coding passages from the UK House of Commons for a research study.

You will code one window: three consecutive sentences from a Member's speech in a debate in the Chamber or Westminster Hall, or from a Member's questions to witnesses in a select committee evidence session. The full speech is shown for context, but you code the window only. References to other Members have been replaced by "Member" or "Members".

Code the window using the coding rubric below.

## Coding rubric

**Relevance.** A window is relevant if it makes a substantive claim about the topic: it states a fact, judgement, policy or demand about it. For a state (China, Russia or Germany), the topic is the country: its government and ruling party, its economy and companies, and its actions at home or abroad. For China this includes Hong Kong, Xinjiang and Tibet, and Taiwan when the window concerns its relations with Beijing. For Net Zero, the topic is climate change and the policies to reach net zero, including energy policy when it is tied to emissions. A reference such as 'Beijing', 'the regime' or 'they' counts when the surrounding speech makes clear what it refers to, but the claim itself must be in the window. A window is not relevant if it names the topic only in a list with nothing said about it, only as a place or backdrop, or only in procedure (see the edge cases below).

**Stance.** Relevant windows are scored on the scales below. Securitisation is coded for every topic. Favourability is coded for the three states only.

| Level | Favourability (states only) | Securitisation Intensity (all topics) | Typical parliamentary context |
|:--:|:---------------------------|:---------------------------|:-----------------|
| **1** | **Strongly hostile:** explicit condemnation of the state's actions, regime or strategic posture; calls for punitive diplomatic or economic measures. | **Non-security, routine:** ordinary policy, commerce, cultural exchange or procedure, with no threat framing. | Trade agreements; academic exchanges; routine energy policy. |
| **2** | **Moderately critical:** concern over specific policies (e.g. market access, human rights) without systemic hostility. | **Low, economic or policy risk:** concern about dependence, cost, supply chains or compliance, without security or existential framing. | Tariff disputes; market competition; the cost of decarbonisation. |
| **3** | **Neutral or balanced:** factual statements, or a balanced weighing of cooperation against competition. | **Moderate, strategic concern:** long-term competition or risk to important national interests, framed as something to monitor rather than as a threat. | Investment in non-critical sectors; geopolitical monitoring; energy dependence. |
| **4** | **Moderately positive:** mutual benefit, constructive engagement or successful cooperation. | **High, security challenge:** the state or issue identified directly as a threat to UK security, such as espionage, cyber activity, foreign interference or infrastructure vulnerability. | 5G and Huawei; cyber operations; energy security as national security. |
| **5** | **Strongly favourable:** active endorsement of partnership, deeper integration, or praise for the state's governance or diplomacy. | **Existential, severe threat:** framed as an acute or existential threat to the UK that calls for emergency or exceptional measures. | Threats to sovereignty; military escalation; climate change described as an existential emergency. |

Table: Human validation coding rubric. Favourability is not coded for Net Zero.

| Relevant | Not relevant |
|:---------|:-------------|
| Huawei and the security of 5G networks | 'countries such as China, India and Brazil', with nothing said about China |
| Chinese investment in UK infrastructure | a visit to Shanghai mentioned as background |
| Hong Kong's national security law; sanctions over Xinjiang | British Chinese communities, unless the window concerns the Chinese state (for example, transnational repression) |
| China's military pressure on Taiwan | trade with Taiwan with no reference to Beijing |
| 'China and Russia threaten our security' (a claim about each) | the name of an all-party group, or 'China' in a procedural reference |
| Chinese students at UK universities, when the window is about China's influence, the income they bring or the risks | china in the sense of porcelain |

Table: Relevance: examples of edge cases for China.

| Topic | Relevant | Not relevant |
|:------|:---------|:-------------|
| Russia | Russia's invasion of Ukraine; sanctions on Russian banks or oligarchs; the Salisbury poisonings as an act of the Russian state; dependence on Russian gas | aid to Ukraine with no reference to Russia; Russian-speaking communities in the UK, unless the window concerns the Russian state |
| Germany | Germany's energy policy or defence spending; Germany used as a benchmark with a claim about it ('Germany trains far more apprentices than we do'); German firms when the window is about the company or German investment | Germany named in a list of comparator countries with nothing said about it; the Second World War as historical backdrop only |
| Net Zero | the cost of reaching net zero; heat pumps or electric vehicle targets; new North Sea licences when tied to emissions; flooding attributed to climate change | energy bills with no reference to emissions or climate; the Climate Change Committee named only in procedure |

Table: Relevance: examples of edge cases for the control topics.

## The window to code

Topic: {{TOPIC}}

Full speech (for context):
"""
{{SPEECH}}
"""

Window (code this):
"""
{{WINDOW}}
"""

## Your answer

{{OUTPUT_FORMAT}}
