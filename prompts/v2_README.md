# Prompt v2: the guidance block and its sources

Companion to `prompts/p6_2_v2.txt` (proposed, not yet frozen). 2026-10-02.

## Rules this block was written under

1. **Every pair is justified by a published clinical or classification source**, listed in
   part 2 and cited by number in part 3. Nothing comes from our own confusion counts or from
   any PHMRC-derived symptom weights (Tariff, InterVA's PHMRC-trained tables): guidance fitted
   to one dataset's errors would travel badly to the next (Michael, 2026-10-02).
2. **Two kinds of source are used.** Clinical descriptions (WHO fact sheets, specialty
   definitions and guidelines) say what each disease looks like as a family can report it.
   Classification rules (ICD-10 Volume 2, the WHO maternal-death definition, the ICD-10
   external-cause chapter) say which of two linked conditions is the *underlying* cause. The
   PHMRC gold-standard definitions are cited for what the 34 labels mean; they define the
   reference standard, not the model.
3. **The form follows LA-VA** (Chen et al. 2025, Appendix A): short pairwise differentials.
   LA-VA prints two adult pairs; the rest of its block is in an appendix the paper does not
   publish. Pairs 1 and 2 restate LA-VA's two; pairs 3 to 11 are written in the same form.
4. **Anything I could not source was removed.** Part 4 lists what changed from the first draft
   and what is still unverified.

The clinical content is still a draft for a physician's review. A citation shows where a
statement comes from; it does not make the pair the right one for this cause list.

## Part 2. Sources

Classification and reference standard

- **[S1]** Murray CJL, Lopez AD, Black R, et al. Population Health Metrics Research Consortium
  gold standard verbal autopsy validation study: design, implementation, and development of
  analysis datasets. *Popul Health Metr* 2011;9:27. doi:10.1186/1478-7954-9-27. Table 3 (gold
  standard levels, with the acute myocardial infarction example); Additional file 5 (target
  cause list reduced to the analysis cause list, which defines the four residual "Other"
  categories); Additional file 6 (gold standard definitions for adults; **not yet read, see
  part 4**). <https://pmc.ncbi.nlm.nih.gov/articles/PMC3160920/>
- **[S2]** WHO. *ICD-10, Volume 2: Instruction manual*, 2019 edition. Section 4.1.3 (basic
  concepts: the underlying cause is "the disease or injury which initiated the train of morbid
  events leading directly to death, or the circumstances of the accident or violence which
  produced the fatal injury"); section 4.2.3 A (accepted sequences: tuberculosis A15–A19 is
  accepted as due to HIV disease); section 4.2.4 A (special instructions on obvious cause: HIV
  disease B20–B24 is an obvious cause of infectious diseases); section 4.2.3 B ("Do not accept
  suicide (X60–X84) as due to any other cause"); section 5.8.1 (maternal death).
  <https://icd.who.int/browse10/Content/statichtml/ICD10Volume2_en_2019.pdf>
- **[S3]** WHO. *ICD-10, Volume 1*, 2019 edition. Chapter XX, External causes of morbidity and
  mortality: accidents V01–X59 (transport V01–V99, falls W00–W19, drowning W65–W74, smoke and
  fire X00–X09, venomous animals X20–X29, accidental poisoning X40–X49), intentional self-harm
  X60–X84, assault X85–Y09, undetermined intent Y10–Y34. Categories E10–E14, diabetes mellitus,
  fourth characters .0 with coma, .2 with renal complications, .5 with peripheral circulatory
  complications (gangrene, ulcer). <https://icd.who.int/browse10/2019/en>
- **[S4]** Chen Y, McCormick TH, Liu L, Datta A. LAVA: Language model assisted verbal autopsy
  for cause-of-death determination. arXiv:2509.09602, 2025. Appendix A (prompt, two adult
  guidance pairs); Appendix C (the residual categories are the least accurately recognised).

Clinical descriptions, by cause

- **[S5]** Thygesen K, Alpert JS, Jaffe AS, et al. Fourth universal definition of myocardial
  infarction (2018). *Eur Heart J* 2019;40:237–269. doi:10.1093/eurheartj/ehy462. Ischaemic
  symptoms: chest, upper-limb, jaw or epigastric discomfort at rest or on exertion, or
  breathlessness or fatigue as equivalents; type 3 MI: cardiac death with symptoms of ischaemia
  before biomarkers are available.
- **[S6]** WHO fact sheet, Cardiovascular diseases, 31 July 2025. Heart attack: pain or
  discomfort in the centre of the chest, arms, left shoulder, jaw or back, with difficulty
  breathing, sweating, nausea, faintness. Stroke: sudden weakness of the face, arm or leg,
  most often on one side; confusion; difficulty speaking; trouble seeing; loss of balance;
  severe headache; loss of consciousness.
  <https://www.who.int/news-room/fact-sheets/detail/cardiovascular-diseases-(cvds)>
- **[S7]** McDonagh TA, et al. 2021 ESC Guidelines for the diagnosis and treatment of acute and
  chronic heart failure. *Eur Heart J* 2021;42:3599–3726. doi:10.1093/eurheartj/ehab368.
  Cardinal symptoms: breathlessness, orthopnoea, ankle swelling, fatigue.
- **[S8]** Aho K, Harmsen P, Hatano S, Marquardsen J, Smirnov VE, Strasser T. Cerebrovascular
  disease in the community: results of a WHO collaborative study. *Bull World Health Organ*
  1980;58:113–130. The WHO stroke definition: rapidly developing focal (or global) disturbance
  of cerebral function lasting more than 24 hours or leading to death, of vascular origin.
- **[S9]** Fisher RS, et al. ILAE official report: a practical clinical definition of epilepsy.
  *Epilepsia* 2014;55:475–482. doi:10.1111/epi.12550. Two unprovoked seizures more than 24 hours
  apart. Also WHO fact sheet, Epilepsy, 7 February 2024 (recurrent seizures: brief episodes of
  involuntary movement, sometimes with loss of consciousness).
  <https://www.who.int/news-room/fact-sheets/detail/epilepsy>
- **[S10]** Lim WS, et al. BTS guidelines for the management of community acquired pneumonia in
  adults: update 2009. *Thorax* 2009;64(Suppl 3):iii1–55. Pneumonia in the community: symptoms
  of an acute lower respiratory tract illness (cough and at least one other lower respiratory
  symptom), new focal chest signs, and a systemic feature (sweating, fever, shivers, aches, or a
  temperature of 38 °C or more).
- **[S11]** WHO fact sheet, Tuberculosis, 24 March 2026: prolonged cough (sometimes with blood),
  chest pain, weakness, fatigue, weight loss, fever, night sweats.
  <https://www.who.int/news-room/fact-sheets/detail/tuberculosis>. WHO consolidated guidelines
  on tuberculosis, Module 2: screening (2021): the four-symptom screen (current cough, fever,
  weight loss, night sweats); a cough of two weeks or more is the specific but insensitive
  screen. <https://www.who.int/publications/i/item/9789240022676>
- **[S12]** WHO. *WHO case definitions of HIV for surveillance and revised clinical staging and
  immunological classification of HIV-related disease in adults and children.* Geneva, 2007.
  ISBN 9789241595629. Clinical stage 2: herpes zoster, recurrent respiratory infections, weight
  loss under 10%; stage 3: weight loss over 10%, unexplained chronic diarrhoea for more than a
  month, unexplained persistent fever, oral candidiasis, pulmonary tuberculosis, severe bacterial
  infections; stage 4: HIV wasting syndrome, extrapulmonary tuberculosis, Kaposi sarcoma, and
  others. <https://iris.who.int/handle/10665/43699> (read through a secondary summary; see part 4).
  Also WHO fact sheet, HIV and AIDS, 27 July 2026: swollen lymph nodes, weight loss, fever,
  diarrhoea, cough; advanced disease: tuberculosis, cryptococcal meningitis, severe bacterial
  infections, lymphomas and Kaposi's sarcoma.
- **[S13]** Global Initiative for Chronic Obstructive Lung Disease. *GOLD 2024 report.* COPD:
  chronic respiratory symptoms (dyspnoea, cough, sputum, exacerbations) with persistent, often
  progressive airflow obstruction. <https://goldcopd.org>. WHO fact sheet, COPD, 10 June 2026:
  difficulty breathing, chronic cough (sometimes with phlegm), tiredness; tobacco smoking and
  household air pollution as the main risk factors.
- **[S14]** Global Initiative for Asthma. *GINA 2024 strategy report.* Asthma: respiratory
  symptoms such as wheeze, shortness of breath, chest tightness and cough that vary over time
  and in intensity. <https://ginasthma.org>. WHO fact sheet, Asthma, 28 April 2026: symptoms
  come and go, often worse at night or during exercise.
- **[S15]** NICE guideline NG12. *Suspected cancer: recognition and referral.* 2015, last
  updated 15 December 2021. Lung 1.1.1–1.1.2 (haemoptysis; cough, fatigue, shortness of breath,
  chest pain, weight loss, appetite loss, in people over 40, especially smokers); oesophageal
  and stomach 1.2.1–1.2.3 (dysphagia; or age 55 and over with weight loss and upper abdominal
  pain, reflux or dyspepsia); colorectal 1.3.1–1.3.3 (rectal bleeding, change in bowel habit,
  iron-deficiency anaemia, rectal or abdominal mass, weight loss with abdominal pain); breast
  1.4.1 (unexplained breast lump; nipple discharge or retraction); prostate 1.6.1–1.6.2
  (malignant-feeling prostate; lower urinary tract symptoms, erectile dysfunction, visible
  haematuria); leukaemia 1.10.1 (pallor, persistent fatigue, unexplained fever, persistent or
  recurrent infection, generalised lymphadenopathy, bruising, bleeding, petechiae,
  hepatosplenomegaly); lymphoma 1.10.8 (unexplained lymphadenopathy or splenomegaly, with fever,
  night sweats, shortness of breath, pruritus or weight loss).
  <https://www.nice.org.uk/guidance/ng12>
- **[S16]** WHO fact sheet, Cervical cancer: irregular bleeding between periods, bleeding after
  intercourse or after the menopause, foul-smelling discharge; pelvic pain and leg swelling when
  advanced. <https://www.who.int/news-room/fact-sheets/detail/cervical-cancer>
- **[S17]** European Association for the Study of the Liver. EASL Clinical Practice Guidelines
  for the management of patients with decompensated cirrhosis. *J Hepatol* 2018;69:406–460.
  Decompensation: ascites, bleeding, encephalopathy, jaundice.
- **[S18]** WHO fact sheet, Diabetes, 14 November 2024: diabetes causes blindness, kidney
  failure, heart attacks, stroke and lower-limb amputation; foot problems leading to
  amputation. <https://www.who.int/news-room/fact-sheets/detail/diabetes>
- **[S19]** KDIGO 2024 Clinical Practice Guideline for the Evaluation and Management of Chronic
  Kidney Disease. *Kidney Int* 2024;105(4S):S117–S314. Kidney failure: GFR category G5.
- **[S20]** WHO fact sheet, Malaria, 4 December 2025: early symptoms fever, headache and chills;
  severe: extreme tiredness, impaired consciousness, convulsions, difficulty breathing, dark or
  bloody urine, jaundice, abnormal bleeding. <https://www.who.int/news-room/fact-sheets/detail/malaria>
- **[S21]** WHO fact sheet, Diarrhoeal disease, 7 March 2024: three or more loose or liquid
  stools a day; acute bloody diarrhoea is dysentery; dehydration is the main threat and the
  usual cause of death. <https://www.who.int/news-room/fact-sheets/detail/diarrhoeal-disease>
- **[S22]** WHO fact sheets, Meningitis (29 September 2026: fever, neck stiffness, confusion,
  headache, sensitivity to light, nausea and vomiting) and Sepsis (3 May 2024: fever or low
  temperature and shivering, fast heart rate and breathing, confusion, extreme pain, clammy
  skin, reduced urine). <https://www.who.int/news-room/fact-sheets/detail/meningitis>,
  <https://www.who.int/news-room/fact-sheets/detail/sepsis>
- **[S23]** WHO fact sheet, Maternal mortality, 7 April 2025: the major direct causes are severe
  bleeding, infection, pre-eclampsia and eclampsia, complications of delivery, and unsafe
  abortion. <https://www.who.int/news-room/fact-sheets/detail/maternal-mortality>
- **[S24]** WHO fact sheets on injuries: Falls, 26 April 2021 (a fall is an event which results
  in a person coming to rest inadvertently on the ground, floor or other lower level; hip
  fractures and head trauma in older people); Drowning, 1 May 2026 (respiratory impairment from
  submersion or immersion in liquid); Burns, 13 October 2023; Snakebite envenoming,
  17 September 2026 (paralysis that stops breathing, bleeding disorders, kidney failure, tissue
  damage); Road traffic injuries, 20 July 2026. <https://www.who.int/news-room/fact-sheets>

## Part 3. The guidance block, pair by pair

The text in the box is what goes into `p6_2_v2.txt`. Under each pair: the sources for each
statement. Cause names are PHMRC's 34 adult labels [S1].

```
ADULT GUIDANCE
```

### Pair 1. ACUTE MYOCARDIAL INFARCTION vs OTHER CARDIOVASCULAR DISEASES

```
- ACUTE MYOCARDIAL INFARCTION vs OTHER CARDIOVASCULAR DISEASES: sudden pain or pressure in the
  centre of the chest, or in the arms, left shoulder, jaw or back, with breathlessness, sweating
  or collapse, and death within hours or days, against months of breathlessness, worse when lying
  flat, with swollen ankles and tiredness and a gradual decline.
```

- LA-VA's first pair [S4].
- Symptoms of a heart attack: [S6]; ischaemic symptoms and equivalents, and cardiac death with
  symptoms of ischaemia as type 3 MI: [S5].
- "Death within hours": PHMRC level 2A for acute myocardial infarction is sudden death within
  six hours of characteristic chest pain when witnessed [S1, Table 3].
- Heart failure, the main member of Other Cardiovascular Diseases: breathlessness, orthopnoea,
  ankle swelling, fatigue [S7]; the group also holds rheumatic and other heart disease [S6].

### Pair 2. AIDS vs TB

```
- AIDS vs TB: a reported HIV infection, or long wasting with chronic diarrhoea for more than a
  month, persistent fever, thrush in the mouth, shingles or repeated infections, against a cough
  of two weeks or more with fever, night sweats, weight loss or blood in the sputum. TB in a
  person with HIV disease is coded to AIDS.
```

- LA-VA's second pair [S4].
- The advanced-HIV picture: WHO clinical stages 2 to 4 [S12]; the fact-sheet list of symptoms
  and AIDS-defining illnesses [S12].
- TB: the WHO symptom list [S11]; "two weeks or more" is the WHO screening threshold for a
  prolonged cough, and fever, night sweats and weight loss are the other three screen symptoms
  [S11]. The earlier draft said three weeks; corrected to two.
- The coding rule: tuberculosis is an accepted sequence due to HIV disease, and HIV disease is
  an obvious cause of infectious diseases, so HIV disease is the underlying cause [S2, 4.2.3 A
  and 4.2.4 A]. Pulmonary TB is itself a WHO stage 3 condition [S12].

### Pair 3. STROKE vs EPILEPSY

```
- STROKE vs EPILEPSY: sudden weakness or numbness of the face, arm or leg on one side, sudden
  confusion or loss of speech, loss of vision or balance, a severe headache or sudden loss of
  consciousness, against repeated fits over months or years, brief episodes of involuntary
  movement sometimes with loss of consciousness.
```

- Stroke symptoms: [S6]; the definition of a stroke as a sudden focal disturbance of brain
  function of vascular origin lasting over 24 hours or leading to death: [S8].
- Epilepsy as recurrent unprovoked seizures: [S9].

### Pair 4. PNEUMONIA vs TB vs COPD vs ASTHMA vs LUNG CANCER

```
- PNEUMONIA vs TB vs COPD vs ASTHMA vs LUNG CANCER: an acute illness of days with cough, fever,
  sweats or shivers and fast or difficult breathing, against a cough of two weeks or more with
  weight loss, night sweats or blood in the sputum, against years of slowly worsening
  breathlessness and cough with phlegm in a smoker or someone exposed to household smoke,
  against wheeze, chest tightness and breathlessness that come and go in attacks, often at night
  or with exertion, against coughing blood or a persistent cough with chest pain, weight loss
  and tiredness over weeks to months, usually in a smoker over 40.
```

- Pneumonia: the BTS community definition [S10]; WHO: an acute respiratory infection of the
  lungs with cough, difficult or fast breathing, fever (the WHO sheet is written for children)
  [WHO fact sheet, Pneumonia in children, 11 November 2022].
- TB: as in pair 2 [S11].
- COPD: [S13].
- Asthma: [S14].
- Lung cancer: NG12 1.1.1 (unexplained haemoptysis, age 40 and over) and 1.1.2 (cough,
  fatigue, shortness of breath, chest pain, weight loss, appetite loss; one symptom suffices in
  a smoker) [S15].

### Pair 5. MALARIA vs OTHER INFECTIOUS DISEASES vs DIARRHEA/DYSENTERY

```
- MALARIA vs OTHER INFECTIOUS DISEASES vs DIARRHEA/DYSENTERY: an acute fever with chills and
  headache in a site where malaria occurs, severe when it brings unconsciousness, convulsions,
  dark urine or jaundice, against an infection that is none of the listed ones, such as fever
  with a stiff neck and confusion, or fever or chills with fast breathing, confusion and little
  urine, against three or more loose or liquid stools a day, bloody in dysentery, with death
  through dehydration.
```

- Malaria: [S20].
- Other Infectious Diseases is PHMRC's residual infectious group [S1, Additional file 5]. Its
  examples here are meningitis and sepsis, from the WHO fact sheets [S22].
- Diarrhoea and dysentery: [S21].

### Pair 6. CIRRHOSIS vs STOMACH, ESOPHAGEAL and COLORECTAL CANCER vs OTHER NON-COMMUNICABLE DISEASES

```
- CIRRHOSIS vs STOMACH, ESOPHAGEAL and COLORECTAL CANCER vs OTHER NON-COMMUNICABLE DISEASES: a
  swollen abdomen with jaundice, vomiting of blood or confusion, often after years of heavy
  drinking or hepatitis, against difficulty swallowing that worsens over months, or persistent
  vomiting and upper abdominal pain with weight loss, or blood in the stool, a change in bowel
  habit or a mass in the abdomen with weight loss, against a chronic non-infectious illness of
  another kind.
```

- Decompensated cirrhosis: ascites, bleeding, encephalopathy, jaundice [S17].
- Oesophageal and stomach cancer: dysphagia; weight loss with upper abdominal pain, reflux or
  dyspepsia [S15, 1.2.1–1.2.3]. Colorectal cancer: rectal bleeding, change in bowel habit,
  abdominal or rectal mass, weight loss with abdominal pain [S15, 1.3.1–1.3.3].
- Other Non-communicable Diseases is PHMRC's residual non-communicable group [S1, Additional
  file 5].

### Pair 7. DIABETES vs RENAL FAILURE

```
- DIABETES vs RENAL FAILURE: a person with known diabetes whose death follows its
  complications, kidney failure, a foot ulcer or gangrene, coma, a heart attack or a stroke, is
  coded to DIABETES as the underlying cause; RENAL FAILURE is kidney failure without that
  history, with puffiness of the face or the whole body and little or no urine.
```

- Complications of diabetes: kidney failure, heart attack, stroke, amputation [S18]; ICD-10's
  own subdivisions of diabetes: with coma, with renal complications, with peripheral circulatory
  complications including gangrene and ulcer [S3, E10–E14].
- The underlying cause is the disease that initiated the train of events [S2, 4.1.3], so the
  diabetes, not the kidney failure that followed it.
- Kidney failure as a disease in its own right: [S19]. The family-reportable signs named here,
  puffiness of the face or body and stopping urinating, are the questionnaire's own items for
  it (PHMRC adult instrument a2_25–a2_28 and a2_52 [S1, Additional file 3]); I found no WHO
  text listing them, so this clause rests on the instrument.

### Pair 8. SITE-SPECIFIC CANCERS

```
- BREAST, CERVICAL, PROSTATE CANCER and LEUKEMIA/LYMPHOMAS: a lump in the breast or a nipple
  that discharges or draws in; bleeding between periods, after intercourse or after the
  menopause with a foul discharge; difficulty passing urine or blood in the urine in an older
  man; pallor, fever, repeated infections, bruising or bleeding, or enlarged glands with night
  sweats and weight loss. Each over months. A cancer at a site that is not in the list is OTHER
  NON-COMMUNICABLE DISEASES.
```

- Breast: NG12 1.4.1 [S15]. Cervical: [S16]. Prostate: NG12 1.6.1–1.6.2 [S15]. Leukaemia: NG12
  1.10.1; lymphoma: NG12 1.10.8 [S15].
- The last sentence follows from the PHMRC cause list, in which only these cancer sites are
  named and all other cancers fall into the residual group [S1, Additional file 5].

### Pair 9. MATERNAL

```
- MATERNAL: the death of a woman while pregnant or within six weeks of the end of a pregnancy,
  from a cause related to or aggravated by the pregnancy, such as heavy bleeding, infection,
  fits or very high blood pressure, an obstructed delivery or an abortion; not an accident or
  an unrelated illness.
```

- The definition, 42 days, "related to or aggravated by the pregnancy or its management, but
  not from accidental or incidental causes": [S2, 5.8.1].
- The main direct causes: [S23].

### Pair 10. INJURIES and intent

```
- INJURIES: name the mechanism. ROAD TRAFFIC for a crash on the road; FALLS for a death that
  follows a fall, also weeks later after a fracture; DROWNING for submersion in water; FIRES
  for burns from fire or flames; POISONINGS for a swallowed, inhaled or injected poison; BITE
  OF VENOMOUS ANIMAL for a snake or other venomous bite. Harm inflicted on purpose by another
  person is HOMICIDE and self-inflicted harm is SUICIDE, whatever the mechanism. OTHER
  INJURIES is an injury by a mechanism not named here.
```

- The mechanisms and the intent split are the structure of ICD-10 Chapter XX: accidents by
  mechanism, intentional self-harm, assault [S3]. ICD-10 does not accept suicide as due to any
  other cause [S2, 4.2.3 B], and the underlying cause of an injury death is "the circumstances
  of the accident or violence which produced the fatal injury" [S2, 4.1.3], which is why a fall
  stays the cause when death comes later from its complications.
- Definitions of a fall, drowning, burns and venomous bites, and fractures after falls in older
  people: [S24].
- Other Injuries is PHMRC's residual injury group [S1, Additional file 5].

### Pair 11. The four OTHER categories

```
- OTHER CARDIOVASCULAR DISEASES, OTHER INFECTIOUS DISEASES, OTHER NON-COMMUNICABLE DISEASES
  and OTHER INJURIES are for a clear picture of that group in which no listed member fits.
  They are not for an unclear case.
```

- The four groups are residual categories of the PHMRC analysis cause list [S1, Additional
  file 5]. LA-VA reports them as the least accurately recognised causes [S4, Appendix C]. The
  second sentence is an instruction, not a clinical claim; it follows from the definition of a
  residual group.

## Part 4. What changed from the first draft, and what is unverified

Changed to match the sources

- TB: "more than three weeks" became "two weeks or more" [S11].
- Acute myocardial infarction: the symptom list now follows WHO and the universal definition
  [S5, S6], and the time course cites PHMRC's own level 2A criterion [S1].
- AIDS: "a reported HIV diagnosis" became "a reported HIV infection", and the symptom list now
  follows the WHO staging [S12].
- Stroke: the symptom list now follows WHO [S6].
- Falls: the "weeks later after a fracture" clause is now justified by the ICD-10 definition of
  the underlying cause for injuries [S2] rather than by assertion.
- Renal failure: the signs are tied to the questionnaire's own items, and that limit is stated.
- Removed: "COPD usually in a smoker" was kept but widened to household smoke [S13]; "asthma
  usually from a younger age" was removed, no source found; "lung cancer with wasting" became
  the NG12 symptom list.

Still unverified

- **PHMRC Additional file 6, the gold standard definitions for adults** [S1], is a Word
  document I have not read. It is the authority on what each of the 34 labels means in this
  data (for example whether PHMRC coded TB-with-HIV to AIDS). Reading it needs a file download.
- **The WHO 2007 HIV staging table** [S12] was read through a secondary summary, not the WHO
  PDF, which refused the automated fetch.
- **ICD-10 Chapter XX ranges** [S3] are quoted from memory of the classification and from a
  secondary listing; the WHO browser page did not render for the automated fetch.
- No pair has yet been reviewed by a physician.
