// Categorical option lists for the claim-entry form.
// Sourced from the distinct values in Dataset5 (see CLAUDE.md primary dataset).

export const DEPARTMENTS = [
  "Cardiology", "Dermatology", "ENT", "Emergency", "General Medicine",
  "Gynecology", "Neurology", "Orthopedics", "Pediatrics", "Surgery",
] as const

export const PROVINCES = ["Central", "North Western", "Northern", "Southern", "Western"] as const

export const DISTRICTS = ["Colombo", "Galle", "Jaffna", "Kandy", "Kurunegala"] as const

export const DIAGNOSES = [
  "Allergic Reaction", "Asthma", "COVID-19", "Chest Infection", "Dengue Fever",
  "Diabetes Mellitus", "Fracture", "Gastritis", "Hypertension", "Migraine",
] as const

export const TREATMENT_TYPES = [
  "ICU Admission", "IV Antibiotics", "Major Surgery", "Medication Therapy",
  "Minor Surgery", "Observation", "Physiotherapy", "Routine Checkup", "Vaccination",
] as const

export const ROOM_TYPES = ["General Ward", "ICU", "Private", "Semi-Private"] as const

export const INSURERS = ["Ceylinco Insurance", "HNB Assurance", "Softlogic Life", "Sri Lanka Insurance"] as const

export const PAYMENT_METHODS = ["Card", "Cash", "Insurance"] as const

export const GENDERS = ["Female", "Male"] as const

export const YES_NO = ["Yes", "No"] as const
export const DOCS = ["Complete", "Incomplete"] as const
export const CODING = ["Correct", "Incorrect"] as const

// A submission-ready default draft — every quality flag clean, so the reviewer
// can flip one flag at a time and watch the predicted probability respond.
export const DEFAULT_CLAIM = {
  Department: "Cardiology",
  Province: "Western",
  District: "Colombo",
  Diagnosis: "Hypertension",
  Treatment_Type: "Medication Therapy",
  Room_Type: "Semi-Private",
  Insurance_Provider: "Ceylinco Insurance",
  Payment_Method: "Insurance",
  Patient_Gender: "Female",
  Patient_Age: 52,
  Length_of_Stay_Days: 3,
  Surgery_Performed: "No",
  Total_Bill_LKR: 185000,
  Preauthorization_Required: "No",
  Preauthorization_Obtained: "No",
  Eligibility_Verified: "Yes",
  Documents_Submitted: "Complete",
  Coding_Accuracy_Flag: "Correct",
} as const
