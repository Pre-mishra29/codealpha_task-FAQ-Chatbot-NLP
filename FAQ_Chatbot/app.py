from flask import Flask,render_template,request,jsonify
import nltk,string
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app=Flask(__name__)
faq={
"What is AI?":"Artificial Intelligence enables machines to mimic human intelligence.",
"What is Machine Learning?":"Machine Learning is a subset of AI that learns from data.",
"What is NLP?":"Natural Language Processing helps computers understand human language.",
"What is ChatGPT?":"ChatGPT is an AI assistant developed by OpenAI.",
"Who created Python?":"Python was created by Guido van Rossum.",
"What is Deep Learning?":"Deep Learning uses neural networks with many layers.",
"What is Data Science?":"Data Science extracts insights from structured and unstructured data.",
"What is Computer Vision?":"Computer Vision allows computers to interpret images and videos."
}
try:
    stop=set(stopwords.words('english'))
except:
    nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')
    stop=set(stopwords.words('english'))

def prep(t):
    try: tok=word_tokenize(t.lower())
    except: nltk.download('punkt_tab'); tok=word_tokenize(t.lower())
    return " ".join([w for w in tok if w not in stop and w not in string.punctuation])

qs=list(faq.keys())
vec=TfidfVectorizer()
X=vec.fit_transform([prep(q) for q in qs])

@app.route('/')
def home(): return render_template('index.html')

@app.route('/chat',methods=['POST'])
def chat():
    q=request.json['message']
    s=cosine_similarity(vec.transform([prep(q)]),X)[0]
    i=s.argmax()
    ans=faq[qs[i]] if s[i]>0.2 else "Sorry, I couldn't find a matching FAQ."
    return jsonify({'response':ans})

if __name__=='__main__':
    app.run(debug=True)
