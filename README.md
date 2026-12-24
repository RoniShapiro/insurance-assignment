# חיזוי העלות השנתית של תביעות ביטוח רכב

מטרת הפרויקט היא לחזות את עלות התביעות השנתית בש״ח לכל נהג על סמך המידע הזמין בעת רכישת הפוליסה.

במחברת השווינו בין Elastic Net ל־Random Forest באמצעות אימות צולב ב־10 קפלים. לאחר הבדיקה על קבוצת המבחן הפנימית אימנו את מודל ה־Elastic Net על כל 45,000 הנהגים. הקובץ `model.pkl` כולל את שלבי העיבוד של המודל וחסם תחתון של אפס לתחזיות. את נתוני הקלט מכינים באמצעות `prepare_data`.

## התקנה

לשחזור סביבת ההרצה השתמשו ב־Python 3.12 ובגרסאות המפורטות בקובץ `requirements.txt`. פתחו מסוף בתיקיית הפרויקט.

ב־macOS או Linux הריצו

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

ב־Windows הריצו ב־PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

לאחר הפעלת הסביבה הריצו

```bash
python -m pip install -r requirements.txt
python -m notebook notebook.ipynb
```

## חיזוי באמצעות המודל השמור

שמרו את `model.pkl` ואת קובץ הנהגים לצד המחברת. בדוגמה שם קובץ הקלט הוא `test.csv`. אין צורך בעמודת המטרה `annual_claim_cost`.

התחילו עם ליבת Python נקייה. הריצו לפי הסדר רק את תאי הקוד השני, השלישי והרביעי במחברת. הם מגדירים את פונקציות הניקוי, את `add_features` ואת `prepare_data`. לאחר מכן הריצו בתא חדש

```python
import joblib

model = joblib.load("model.pkl")
df_test = pd.read_csv("test.csv")
X = prepare_data(df_test)
y_pred = model.predict(X)

assert y_pred.shape == (len(df_test),)
assert np.isfinite(y_pred).all() and (y_pred >= 0).all()
print(y_pred[:5])
```

התחזיות נשמרות ב־`y_pred` לפי סדר השורות בקובץ הקלט.

## הרצה מלאה ואימון מחדש

שמרו את נתוני האימון בשם `dataset.csv` לצד המחברת. אם קיים גם `dataset_class.csv`, המחברת תיתן לו עדיפות.

הפעילו מחדש את הליבה ובחרו `Run All`. בסיום ההרצה המחברת כותבת מחדש את `model.pkl`, טוענת אותו ובודקת שהתחזיות נשמרו לאחר הטעינה.
