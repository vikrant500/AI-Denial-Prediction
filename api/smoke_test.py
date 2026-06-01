"""Smoke test for the running FastAPI service. Run after `uvicorn api.app.main:app` is up."""
import json
import sys
import httpx

BASE = "http://127.0.0.1:8000"
client = httpx.Client(base_url=BASE, timeout=30.0)

PASSED = 0
FAILED = 0


def check(label: str, ok: bool, detail: str = "") -> None:
    global PASSED, FAILED
    mark = "PASS" if ok else "FAIL"
    print(f"[{mark}] {label}" + (f" — {detail}" if detail else ""))
    if ok:
        PASSED += 1
    else:
        FAILED += 1


def main() -> int:
    # 1. Health
    r = client.get("/health")
    check("GET /health 200", r.status_code == 200 and r.json() == {"status": "ok"})

    # 2. Dashboard metrics
    r = client.get("/api/dashboard/metrics")
    check("GET /api/dashboard/metrics 200", r.status_code == 200)
    m = r.json()
    check("dashboard.total_claims > 0", m.get("total_claims", 0) > 0,
          detail=f"total_claims={m.get('total_claims')}")
    check("dashboard.risk_band_counts has low/medium/high",
          set(m.get("risk_band_counts", {}).keys()) >= {"low", "medium", "high"})
    print("    KPIs:", json.dumps({
        "total_claims": m.get("total_claims"),
        "predicted_denial_rate": round(m.get("predicted_denial_rate", 0), 4),
        "actual_denial_rate": round(m.get("actual_denial_rate") or 0, 4),
        "risk_band_counts": m.get("risk_band_counts"),
    }, indent=2))

    # 3. List claims sorted by risk desc
    r = client.get("/api/claims", params={"limit": 5, "sort": "predicted_proba", "order": "desc"})
    check("GET /api/claims 200", r.status_code == 200)
    cl = r.json()
    check("claims.total > 0", cl.get("total", 0) > 0, detail=f"total={cl.get('total')}")
    items = cl.get("items", [])
    check("returned 5 items", len(items) == 5, detail=f"got {len(items)}")
    probas = [i["predicted_proba"] for i in items]
    check("items sorted by predicted_proba desc",
          probas == sorted(probas, reverse=True),
          detail=str([round(p, 3) for p in probas]))

    if items:
        first = items[0]
        print(f"    Highest-risk claim: id={first['id']} proba={first['predicted_proba']:.3f} "
              f"({first['risk_band']}) — {first['Diagnosis']} / {first['Department']}")

        # 4. Detail
        r = client.get(f"/api/claims/{first['id']}")
        check(f"GET /api/claims/{first['id']} 200", r.status_code == 200)

        # 5. Explanation for this claim
        r = client.get(f"/api/claims/{first['id']}/explanation")
        check(f"GET /api/claims/{first['id']}/explanation 200", r.status_code == 200)
        if r.status_code == 200:
            e = r.json()
            check("explanation has top_features", len(e.get("top_features", [])) > 0)
            check("explanation has base_value", "base_value" in e)
            print(f"    Top 3 contributors for claim {first['id']}:")
            for tf in e.get("top_features", [])[:3]:
                arrow = "↑" if tf["shap_value"] > 0 else "↓"
                print(f"      {arrow} {tf['feature']}={tf['value']!r:35s} shap={tf['shap_value']:+.3f}")
            if e.get("suggested_fixes"):
                print(f"    Suggested fixes:")
                for fix in e["suggested_fixes"]:
                    print(f"      • {fix}")

    # 6. /api/predict on a synthetic claim — a "good" one
    good_claim = {
        "District": "Colombo", "Province": "Western", "Department": "Cardiology",
        "Patient_Gender": "Female", "Patient_Age": 35, "Diagnosis": "Hypertension",
        "Treatment_Type": "Medication Therapy", "Doctor_Specialty": "Cardiology",
        "Room_Type": "Private", "Lab_Tests_Conducted": 2, "Surgery_Performed": "No",
        "Medication_Cost_LKR": 15000.0, "Room_Charges_LKR": 30000.0,
        "Lab_Charges_LKR": 5000.0, "Doctor_Fee_LKR": 25000.0,
        "Insurance_Provider": "Ceylinco Insurance", "Payment_Method": "Insurance",
        "Total_Bill_LKR": 75000.0, "Length_of_Stay_Days": 2,
        "Year": 2024, "Month": 3,
        "Preauthorization_Required": "Yes", "Preauthorization_Obtained": "Yes",
        "Eligibility_Verified": "Yes", "Documents_Submitted": "Complete",
        "Coding_Accuracy_Flag": "Correct",
    }
    r = client.post("/api/predict", json=good_claim)
    check("POST /api/predict (good claim) 200", r.status_code == 200)
    if r.status_code == 200:
        p = r.json()
        print(f"    Good claim → proba={p['predicted_proba']:.3f} ({p['risk_band']}) class={p['predicted_class']}")
        check("good claim predicted as low risk", p["risk_band"] in ("low", "medium"),
              detail=f"risk_band={p['risk_band']}")

    # 7. /api/predict on a "bad" claim
    bad_claim = dict(good_claim,
                     Eligibility_Verified="No",
                     Documents_Submitted="Incomplete",
                     Coding_Accuracy_Flag="Incorrect",
                     Preauthorization_Obtained="No")
    r = client.post("/api/predict", json=bad_claim)
    check("POST /api/predict (bad claim) 200", r.status_code == 200)
    if r.status_code == 200:
        p = r.json()
        print(f"    Bad claim → proba={p['predicted_proba']:.3f} ({p['risk_band']}) class={p['predicted_class']}")
        check("bad claim predicted as high risk", p["risk_band"] == "high",
              detail=f"risk_band={p['risk_band']}")

    # 8. /api/explain on the bad claim
    r = client.post("/api/explain", json=bad_claim)
    check("POST /api/explain (bad claim) 200", r.status_code == 200)
    if r.status_code == 200:
        e = r.json()
        check("explain returned suggested_fixes for bad claim",
              len(e.get("suggested_fixes", [])) >= 1,
              detail=f"{len(e.get('suggested_fixes', []))} suggestions")
        print(f"    Bad claim explanation — top 3:")
        for tf in e.get("top_features", [])[:3]:
            arrow = "↑" if tf["shap_value"] > 0 else "↓"
            print(f"      {arrow} {tf['feature']}={tf['value']!r:35s} shap={tf['shap_value']:+.3f}")
        for fix in e.get("suggested_fixes", []):
            print(f"      • {fix}")

    # 9. Filter by risk_band=high
    r = client.get("/api/claims", params={"limit": 3, "risk_band": "high"})
    check("GET /api/claims?risk_band=high 200", r.status_code == 200)
    if r.status_code == 200:
        items = r.json().get("items", [])
        check("all returned items are high risk",
              all(i["risk_band"] == "high" for i in items),
              detail=f"got bands: {[i['risk_band'] for i in items]}")

    print()
    print(f"PASSED: {PASSED}    FAILED: {FAILED}")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
