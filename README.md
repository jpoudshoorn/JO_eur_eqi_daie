Projectoverzicht

Deze projectprototype verwerkt binnenkomende documenten via een Apache Airflow-pipeline. Bestanden kunnen EML-, MSG-, PDF- of afbeeldingsformaat hebben. 
De pipeline valideert namen, maskeert persoonsgegevens zoals paspoorten, haalt aanvullende cliëntgegevens uit PostgreSQL op en genereert XML-bestanden.

Processtappen
Bestanden valideren
Nieuwe bestanden worden gecontroleerd op geldige naam en datum.
Ongeldige bestanden gaan naar data/dlq/.

Batchvorming
Geldige bestanden worden naar data/stage_step2/ verplaatst.
Verwerking start bij 25 bestanden of na maximaal 15 minuten wachten.

Maskeren
Paspoortgegevens worden gemaskeerd met OCR en OpenCV.
Onzekere resultaten gaan naar data/manual_review/.
Gemaskeerde bestanden worden naar data/masked/ verplaatst.

Cliëntgegevens ophalen
De pipeline haalt gegevens op uit een PostgreSQL-database.
Bij databaseproblemen worden de bestanden teruggezet naar data/stage_step2/.

XML genereren en afleveren
Het gemaskeerde EML-bestand wordt als eerste naar data/output/ verplaatst.
Daarna worden de bijbehorende XML-bestanden geschreven.

Technieken
Apache Airflow 2.11.2, PostgreSQL, Python, OpenCV, RapidOCR, PyMuPDF en Docker Compose.
