# === Importing Libraries ==============================

import re

import html


# === Feature Engineering ==============================

EMAIL_PATTERN = re.compile(r'\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b')

URL_PATTERN = re.compile(
    r'(?:https?://|www\.)\S+'
    r'|\b[a-z0-9\-]+(?:\.[a-z0-9\-]+)*\.(?:com|net|org|info|biz|tv|co\.uk|uk)\b(?:/\S*)?',
    flags=re.IGNORECASE,
)

PHONE_PATTERN = re.compile(r'(?<!\d)\+?\d(?:[\s\-]?\d){9,13}(?!\d)')


def clean_text(text):

    text = html.unescape(str(text))        

    text = text.lower().strip()                                  

    text = EMAIL_PATTERN.sub(' email ', text)                    

    text = URL_PATTERN.sub(' url ', text)                       

    text = PHONE_PATTERN.sub(' phone-number ', text)             

    return re.sub(r'\s+', ' ', text).strip()             



def feature_construct(message):

    return message['Message'].apply(clean_text)
