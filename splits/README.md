# Split manifests

Place patient-level or subject-level split manifests here.

Recommended columns:

```csv
case_id,partition
case_001,train
case_002,val
case_003,test
```

For Figshare/FBTS, `case_id` should identify the patient or tumor case when available. For BraTS 2021, `case_id` should be the subject-volume identifier. Do not split slices from the same patient/subject across training, validation, and test partitions.
