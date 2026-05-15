python -m venv venv

venv\Scripts\activate

pip install -r requirements.txt

-- esto es si no esta incorporado en el código --
cuando se esta en "venv" hacer ->  python
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('stopwords')

para salir de (venv) -> deactivate
 