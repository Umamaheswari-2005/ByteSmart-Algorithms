import requests
import pandas as pd
from datetime import datetime

# ============================================================
# TEST CASE AUTOMATION
# Predictive Campus Life Wellness Sentinel
# ============================================================
# This script sends multiple test cases to the Dockerized
# Flask /predict endpoint and saves the prediction results
# into a CSV file.
#
# Docker API must be running at:
# http://localhost:5000
# ============================================================

API_URL = "http://localhost:5000/predict"

test_cases = [
    {
        "test_case_id": "TC-01",
        "description": "High engagement student",
        "data": {
            "Graduation_Year": 2027,
            "Achievement_Award_Count": 5,
            "LMS_Login_Count": 30,
            "LMS_Active_Days": 15,
            "Attendance_Percentage": 95,
            "Library_Login_Count": 15,
            "Academic_Assessment_Average": 90,
            "Assignment_Submission_Rate": 98,
            "Cultural_Event_Participation_Count": 6,
            "Club_Sports_Participation_Count": 5,
            "Academic_Advisor_Mentor_Meeting_Count": 2,
            "Cumulative_GPA": 9.2,
            "Department": "Computer Science and Engineering"
        }
    },
    {
        "test_case_id": "TC-02",
        "description": "Low engagement student",
        "data": {
            "Graduation_Year": 2027,
            "Achievement_Award_Count": 0,
            "LMS_Login_Count": 3,
            "LMS_Active_Days": 2,
            "Attendance_Percentage": 55,
            "Library_Login_Count": 1,
            "Academic_Assessment_Average": 45,
            "Assignment_Submission_Rate": 50,
            "Cultural_Event_Participation_Count": 0,
            "Club_Sports_Participation_Count": 0,
            "Academic_Advisor_Mentor_Meeting_Count": 0,
            "Cumulative_GPA": 5.5,
            "Department": "Computer Science and Engineering"
        }
    },
    {
        "test_case_id": "TC-03",
        "description": "Moderate engagement student",
        "data": {
            "Graduation_Year": 2027,
            "Achievement_Award_Count": 2,
            "LMS_Login_Count": 18,
            "LMS_Active_Days": 10,
            "Attendance_Percentage": 82,
            "Library_Login_Count": 8,
            "Academic_Assessment_Average": 74,
            "Assignment_Submission_Rate": 88,
            "Cultural_Event_Participation_Count": 3,
            "Club_Sports_Participation_Count": 2,
            "Academic_Advisor_Mentor_Meeting_Count": 1,
            "Cumulative_GPA": 7.8,
            "Department": "Computer Science and Engineering"
        }
    },
    {
        "test_case_id": "TC-04",
        "description": "High academic performance",
        "data": {
            "Graduation_Year": 2028,
            "Achievement_Award_Count": 4,
            "LMS_Login_Count": 27,
            "LMS_Active_Days": 14,
            "Attendance_Percentage": 92,
            "Library_Login_Count": 12,
            "Academic_Assessment_Average": 88,
            "Assignment_Submission_Rate": 95,
            "Cultural_Event_Participation_Count": 4,
            "Club_Sports_Participation_Count": 3,
            "Academic_Advisor_Mentor_Meeting_Count": 2,
            "Cumulative_GPA": 9.0,
            "Department": "Information Technology"
        }
    },
    {
        "test_case_id": "TC-05",
        "description": "Low attendance and academic activity",
        "data": {
            "Graduation_Year": 2028,
            "Achievement_Award_Count": 0,
            "LMS_Login_Count": 5,
            "LMS_Active_Days": 3,
            "Attendance_Percentage": 60,
            "Library_Login_Count": 2,
            "Academic_Assessment_Average": 50,
            "Assignment_Submission_Rate": 55,
            "Cultural_Event_Participation_Count": 1,
            "Club_Sports_Participation_Count": 0,
            "Academic_Advisor_Mentor_Meeting_Count": 0,
            "Cumulative_GPA": 5.8,
            "Department": "Information Technology"
        }
    },
    {
        "test_case_id": "TC-06",
        "description": "Good academic performance with moderate participation",
        "data": {
            "Graduation_Year": 2026,
            "Achievement_Award_Count": 2,
            "LMS_Login_Count": 22,
            "LMS_Active_Days": 11,
            "Attendance_Percentage": 87,
            "Library_Login_Count": 7,
            "Academic_Assessment_Average": 80,
            "Assignment_Submission_Rate": 91,
            "Cultural_Event_Participation_Count": 2,
            "Club_Sports_Participation_Count": 1,
            "Academic_Advisor_Mentor_Meeting_Count": 1,
            "Cumulative_GPA": 8.3,
            "Department": "Artificial Intelligence and Data Science"
        }
    },
    {
        "test_case_id": "TC-07",
        "description": "Very low campus engagement",
        "data": {
            "Graduation_Year": 2029,
            "Achievement_Award_Count": 0,
            "LMS_Login_Count": 2,
            "LMS_Active_Days": 1,
            "Attendance_Percentage": 48,
            "Library_Login_Count": 0,
            "Academic_Assessment_Average": 40,
            "Assignment_Submission_Rate": 42,
            "Cultural_Event_Participation_Count": 0,
            "Club_Sports_Participation_Count": 0,
            "Academic_Advisor_Mentor_Meeting_Count": 0,
            "Cumulative_GPA": 5.0,
            "Department": "Electronics and Communication Engineering"
        }
    },
    {
        "test_case_id": "TC-08",
        "description": "Strong overall engagement",
        "data": {
            "Graduation_Year": 2029,
            "Achievement_Award_Count": 3,
            "LMS_Login_Count": 25,
            "LMS_Active_Days": 13,
            "Attendance_Percentage": 90,
            "Library_Login_Count": 10,
            "Academic_Assessment_Average": 85,
            "Assignment_Submission_Rate": 94,
            "Cultural_Event_Participation_Count": 5,
            "Club_Sports_Participation_Count": 4,
            "Academic_Advisor_Mentor_Meeting_Count": 2,
            "Cumulative_GPA": 8.8,
            "Department": "Electronics and Communication Engineering"
        }
    },
    {
        "test_case_id": "TC-09",
        "description": "Average student profile",
        "data": {
            "Graduation_Year": 2027,
            "Achievement_Award_Count": 1,
            "LMS_Login_Count": 12,
            "LMS_Active_Days": 7,
            "Attendance_Percentage": 75,
            "Library_Login_Count": 5,
            "Academic_Assessment_Average": 68,
            "Assignment_Submission_Rate": 75,
            "Cultural_Event_Participation_Count": 2,
            "Club_Sports_Participation_Count": 1,
            "Academic_Advisor_Mentor_Meeting_Count": 1,
            "Cumulative_GPA": 7.0,
            "Department": "Computer Science and Engineering"
        }
    },
    {
        "test_case_id": "TC-10",
        "description": "High attendance but lower extracurricular participation",
        "data": {
            "Graduation_Year": 2026,
            "Achievement_Award_Count": 1,
            "LMS_Login_Count": 20,
            "LMS_Active_Days": 10,
            "Attendance_Percentage": 93,
            "Library_Login_Count": 9,
            "Academic_Assessment_Average": 78,
            "Assignment_Submission_Rate": 90,
            "Cultural_Event_Participation_Count": 0,
            "Club_Sports_Participation_Count": 0,
            "Academic_Advisor_Mentor_Meeting_Count": 1,
            "Cumulative_GPA": 8.0,
            "Department": "Mechanical Engineering"
        }
    }
]


def run_test_cases():
    results = []

    print("=" * 70)
    print("CAMPUS LIFE WELLNESS SENTINEL - DOCKER TEST CASES")
    print("=" * 70)

    for test_case in test_cases:
        test_id = test_case["test_case_id"]
        description = test_case["description"]
        student_data = test_case["data"]

        print(f"\nRunning {test_id}: {description}")

        result_row = {
            "Test_Case_ID": test_id,
            "Description": description,
            **student_data
        }

        try:
            response = requests.post(
                API_URL,
                json=student_data,
                timeout=30
            )

            result_row["HTTP_Status"] = response.status_code

            try:
                response_data = response.json()
            except Exception:
                response_data = {}

            result_row["Predicted_Risk_Level"] = response_data.get(
                "predicted_risk_level", ""
            )

            probabilities = response_data.get("probabilities", {})

            result_row["Low_Probability"] = probabilities.get("Low", "")
            result_row["Medium_Probability"] = probabilities.get("Medium", "")
            result_row["High_Probability"] = probabilities.get("High", "")

            result_row["Source"] = response_data.get("source", "")
            result_row["RabbitMQ_Published"] = response_data.get(
                "rabbitmq_published", ""
            )
            result_row["Request_ID"] = response_data.get("request_id", "")

            if response.status_code == 200:
                result_row["Test_Result"] = "PASS"
                print("Result: PASS")
                print(
                    "Predicted Risk:",
                    response_data.get("predicted_risk_level", "N/A")
                )
                print("Source:", response_data.get("source", "N/A"))
            else:
                result_row["Test_Result"] = "FAIL"
                print("Result: FAIL")
                print("HTTP Status:", response.status_code)

        except requests.exceptions.ConnectionError:
            result_row["HTTP_Status"] = ""
            result_row["Test_Result"] = "FAIL"
            result_row["Error"] = (
                "Could not connect to Docker API. "
                "Make sure the container is running on port 5000."
            )
            print("Result: FAIL - Docker API not reachable")

        except Exception as e:
            result_row["HTTP_Status"] = ""
            result_row["Test_Result"] = "FAIL"
            result_row["Error"] = str(e)
            print("Result: FAIL -", str(e))

        results.append(result_row)

    # Save all results into a CSV file in the same folder
    output_file = "docker_testcase_results.csv"
    df = pd.DataFrame(results)
    df.to_csv(output_file, index=False)

    # Also save an Excel file for the internship report
    excel_file = "docker_testcase_results.xlsx"
    df.to_excel(excel_file, index=False)

    print("\n" + "=" * 70)
    print("TESTING COMPLETED")
    print("=" * 70)
    print(f"CSV result file   : {output_file}")
    print(f"Excel result file : {excel_file}")
    print(f"Total test cases  : {len(results)}")
    print(f"Passed            : {(df['Test_Result'] == 'PASS').sum()}")
    print(f"Failed            : {(df['Test_Result'] == 'FAIL').sum()}")
    print("=" * 70)


if __name__ == "__main__":
    run_test_cases()
