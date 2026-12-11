# Demo Guide

## Install

```powershell
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Start

```powershell
.\venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## Health

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Expected: `status = ok`.

## Supported question

```powershell
$body = @{question="How many annual leave days do permanent employees receive?"} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask -ContentType "application/json" -Body $body
```

Expected: `answered=true` and citations to the applicable annual-leave
sections. Permanent eligibility and full-time entitlement are separate facts.

## Compound travel and expense question

Use the exact NGN 70,000 compound question. Verify that citations include:

- `04_business_travel_policy`, section `4`
- `05_expense_reimbursement_policy`, section `3`

The result must not cite payroll or include unrelated international-hotel text.

## Unsupported question

```powershell
$body = @{question="What pension contribution percentage does the company pay?"} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask -ContentType "application/json" -Body $body
```

Expected exactly:

```json
{
  "question": "What pension contribution percentage does the company pay?",
  "answered": false,
  "answer": "The policy documents do not contain information about this.",
  "citations": []
}
```
