# Cause maps

A cause map turns one engine's cause list into a label space's. It is a hash-pinned artifact,
like a label space: the map's hash is part of an arm's configuration hash, so a run always says
which map produced it, and changing the map means the arm must run again.

Maps live in `cause_maps/`, not in `label_spaces/`: they are not cause lists, and
`va labels list` reads every file in that directory.

## interva5_to_rakai_study34

| Field | Value |
|---|---|
| File | `cause_maps/interva5_to_rakai_study34.yaml` |
| From | InterVA-5's 61 causes (`causetextV5` in InterVA5 1.1.3) |
| To | `rakai_study34`, the study's 34 causes |
| Version | 0.1.0, `verified: true` |
| Source | Nabukalu D, et al. (2026). PLOS Global Public Health. doi:10.1371/journal.pgph.0006223 |
| Tables | S1 (harmonisation of physician, InterVA-5 and InSilicoVA causes) and S3 (ICD-10 to the WHO and broad lists) |
| Checked by | Michael Yudanin, 2026-09-16 |

Used by P1 (`va run p1`). P2 will need its own map: S1's InSilicoVA column is not identical to
its InterVA-5 column.

### Three things a reader should know

1. **Six entries come from S3, not S1.** S1 gives no InterVA name for Measles, Tetanus,
   Pertussis, Dengue fever, Ectopic pregnancy and Anaemia of pregnancy — most likely none
   occurred in the study's data. Each is filled from the category S3 gives it. They are marked
   *from S3* in the table below.
2. **Stroke and chronic obstructive pulmonary disease sit under Cardiac disease.** That is the
   anchor study's own harmonisation, carried over unchanged so our numbers can be compared
   with theirs.
3. **S1's column is headed InterVA-4**, but its names match InterVA-5's list and the paper's
   methods say InterVA-5.

### The map

One row per study cause, with the InterVA-5 causes that map to it.

| Study cause | InterVA-5 causes |
|---|---|
| Acute respiratory infection including pneumonia | `Acute resp infect incl pneumonia` |
| Sepsis (non-obstetric) | `Sepsis (non-obstetric)` |
| Diarrhoeal diseases | `Diarrhoeal diseases` |
| Malaria | `Malaria` |
| Meningitis and encephalitis | `Meningitis and encephalitis` |
| Other and unspecified infectious diseases | `Dengue fever` *(from S3)*, `Haemorrhagic fever (non-dengue)`, `Measles` *(from S3)*, `Other and unspecified infect dis`, `Pertussis` *(from S3)*, `Tetanus` *(from S3)* |
| HIV/AIDS/TB | `HIV/AIDS related death`, `Pulmonary tuberculosis` |
| Oral neoplasms | `Oral neoplasms` |
| Digestive neoplasms | `Digestive neoplasms` |
| Respiratory neoplasms | `Respiratory neoplasms` |
| Breast neoplasms | `Breast neoplasms` |
| Reproductive neoplasms | `Reproductive neoplasms MF` |
| Other and unspecified neoplasms | `Other and unspecified neoplasms` |
| Severe anaemia | `Severe anaemia` |
| Severe malnutrition | `Severe malnutrition` |
| Diabetes mellitus | `Diabetes mellitus` |
| Liver disease | `Liver cirrhosis` |
| Acute abdomen | `Acute abdomen` |
| Renal failure | `Renal failure` |
| Cardiac disease | `Acute cardiac disease`, `Chronic obstructive pulmonary dis`, `Other and unspecified cardiac dis`, `Stroke` |
| Other and unspecified NCD | `Asthma`, `Other and unspecified NCD`, `Sickle cell with crisis` |
| Epilepsy | `Epilepsy` |
| Abortion-related death | `Abortion-related death` |
| Obstetric haemorrhage | `Obstetric haemorrhage` |
| Other and unspecified maternal CoD | `Anaemia of pregnancy` *(from S3)*, `Congenital malformation`, `Ectopic pregnancy` *(from S3)*, `Obstructed labour`, `Other and unspecified maternal CoD`, `Pregnancy-induced hypertension`, `Pregnancy-related sepsis`, `Ruptured uterus` |
| Transport accident | `Other transport accident`, `Road traffic accident` |
| Accidental poisoning and noxious substance | `Accid poisoning & noxious subs` |
| Contact with venomous plant or animal | `Contact with venomous plant/animal` |
| Assault | `Assault` |
| Accidental drowning and submersion | `Accid drowning and submersion` |
| Accidental exposure to smoke fire and flame | `Accid expos to smoke fire & flame` |
| Intentional self-harm | `Intentional self-harm` |
| Accidental fall | `Accid fall` |
| Other and unspecified external CoD | `Exposure to force of nature`, `Other and unspecified external CoD` |

### Dropped: outside the study population

The study population is adults 15+, so these InterVA-5 causes cannot belong to a record here.
Their probability is removed and the row renormalised. Each run reports the mass dropped, and
on the format twin it was 0.0000 for every record.

- `Prematurity`
- `Birth asphyxia`
- `Neonatal pneumonia`
- `Neonatal sepsis`
- `Other and unspecified neonatal CoD`
- `Fresh stillbirth`
- `Macerated stillbirth`

### Changing the map

Edit the YAML, then run the arm again. The map's hash is part of the arm's configuration hash,
so a stored run keeps the map it used and a new map produces a new configuration. Never edit a
stored run.

A per-line review sheet against S1 is in Drive:
`Capstone/Context/2026-09-16/cause-map-review-sheet.md`.
