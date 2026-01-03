import re
import time
from sklearn.datasets import load_files
from collections import defaultdict

# --- مرحله ۱: بارگذاری داده‌ها (روش دستی و تضمینی) ---
print("Loading data directly from local folders...")

# مسیر دقیق پوشه‌هایی که در اسکرین‌شات شما بود
# نکته: r قبل از کوتیشن باعث می‌شود پایتون بک‌اسلش‌ها را درست بخواند
path_train = r"C:\Users\Mohammad Sarvari\scikit_learn_data\20news_home\20news-bydate-train"
path_test = r"C:\Users\Mohammad Sarvari\scikit_learn_data\20news_home\20news-bydate-test"

try:
    # خواندن پوشه Train
    # encoding='latin1' برای این دیتاست لازم است تا به ارور کاراکتر نخوریم
    print("Reading training set...")
    data_train = load_files(path_train, encoding='latin1')
    
    # خواندن پوشه Test
    print("Reading test set...")
    data_test = load_files(path_test, encoding='latin1')
    
    # ترکیب هر دو لیست
    documents = data_train.data + data_test.data
    print(f"Successfully loaded {len(documents)} documents.")
    
except Exception as e:
    print(f"\nError: {e}")
    print("Hint: Check if the path exists and contains category folders.")
    exit()

# --- لیست کلمات توقف (Stopwords) ---
STOPWORDS = set([
    'the', 'of', 'and', 'to', 'in', 'a', 'is', 'that', 'for', 'it', 'as', 'was', 'with', 
    'on', 'are', 'be', 'this', 'by', 'at', 'an', 'or', 'from', 'not', 'but', 'have', 'has', 
    'had', 'they', 'you', 'we', 'can', 'will', 'if', 'would', 'one', 'all', 'subject', 'lines', 'organization'
])

# --- مرحله ۲: ساخت Inverted Index ---
print("Building Inverted Index...")
start_time = time.time()

inverted_index = defaultdict(list)

for doc_id, text in enumerate(documents):
    # متن را کوچک کرده و کلمات را جدا می‌کنیم
    # با رجکس کلمات متداول انگلیسی را می‌گیریم
    tokens = re.findall(r'\b[a-z]{3,}\b', text.lower())
    
    unique_tokens = set(tokens)
    
    for token in unique_tokens:
        if token not in STOPWORDS:
            inverted_index[token].append(doc_id)

# مرتب‌سازی لیست‌های DocID (حیاتی برای الگوریتم اشتراک)
for term in inverted_index:
    inverted_index[term].sort()

end_time = time.time()

print(f"Inverted Index built in {end_time - start_time:.2f} seconds.")
print(f"Vocabulary Size: {len(inverted_index)} unique terms")

# --- تست ایندکس ---
sample = 'internet'
if sample in inverted_index:
    print(f"Sample '{sample}' found in {len(inverted_index[sample])} documents.")



import random

# --- مرحله ۳: تولید ۱۰,۰۰۰ کوئری تصادفی ---
print("\nGenerating 10,000 random queries...")

# تبدیل کلیدهای دیکشنری به لیست برای انتخاب تصادفی
vocabulary = list(inverted_index.keys())

queries = []
for _ in range(10000):
    # طول کوئری: عددی تصادفی بین ۴ تا ۶ (بیشتر از ۳ طبق صورت سوال)
    query_length = random.randint(4, 6)
    
    # انتخاب کلمات تصادفی از کل کلمات موجود
    query_terms = random.sample(vocabulary, query_length)
    queries.append(query_terms)

print(f"Generated {len(queries)} queries.")
print(f"Sample Query: {queries[0]}")

# --- مرحله ۴: تعریف تابع اشتراک (Intersection) ---
# این تابع دو لیست مرتب شده می‌گیرد و اشتراک آن‌ها را برمی‌گرداند
# پیچیدگی زمانی: O(N + M) - خطی
def intersect(list1, list2):
    answer = []
    i = 0 # اشاره‌گر لیست اول
    j = 0 # اشاره‌گر لیست دوم
    
    len1 = len(list1)
    len2 = len(list2)
    
    while i < len1 and j < len2:
        doc1 = list1[i]
        doc2 = list2[j]
        
        if doc1 == doc2:
            answer.append(doc1)
            i += 1
            j += 1
        elif doc1 < doc2:
            i += 1
        else:
            j += 1
            
    return answer

print("Intersection function defined.")


import time
import matplotlib.pyplot as plt
import numpy as np

# --- توابع کمکی اجرای کوئری ---

def solve_query(sorted_terms):
    """
    این تابع کلمات مرتب شده را می‌گیرد و اشتراک آن‌ها را محاسبه می‌کند.
    """
    if not sorted_terms:
        return []
    
    # شروع با لیست پستینگ اولین کلمه
    result_docs = inverted_index[sorted_terms[0]]
    
    # اشتراک‌گیری پی‌درپی با کلمات بعدی
    for i in range(1, len(sorted_terms)):
        next_term_docs = inverted_index[sorted_terms[i]]
        # اگر در هر مرحله اشتراک خالی شد، نتیجه نهایی هم خالی است (Short-circuit)
        if not result_docs:
            break
        result_docs = intersect(result_docs, next_term_docs)
        
    return result_docs

# --- مرحله ۵ و ۶: اجرا و ثبت زمان‌ها ---
print("\nRunning queries with optimization strategies...")

times_view1 = [] # زمان‌های دیدگاه ۱
times_view2 = [] # زمان‌های دیدگاه ۲

# برای جلوگیری از خطای تقسیم بر صفر یا ایندکس، چک می‌کنیم کوئری خالی نباشد
valid_queries_count = 0

print("Processing 10,000 queries (this might take a moment)...")

for q_idx, terms in enumerate(queries):
    # کپی کردن لیست کلمات تا لیست اصلی دستکاری نشود
    q_terms = terms[:]
    
    # --- دیدگاه ۱: مرتب‌سازی بر اساس طول Inverted Index (Frequency) ---
    # منطق: کلمات با فرکانس کمتر (لیست کوتاه‌تر) اول بیایند
    # sort key: len(inverted_index[t])
    t0 = time.perf_counter()
    
    terms_view1 = sorted(q_terms, key=lambda t: len(inverted_index[t]))
    solve_query(terms_view1)
    
    t1 = time.perf_counter()
    times_view1.append(t1 - t0)
    
    # --- دیدگاه ۲: مرتب‌سازی بر اساس مقدار آخرین خانه Index ---
    # منطق: کلماتی که آخرین DocID آن‌ها کوچکتر است اول بیایند
    # sort key: inverted_index[t][-1]
    t0 = time.perf_counter()
    
    terms_view2 = sorted(q_terms, key=lambda t: inverted_index[t][-1])
    solve_query(terms_view2)
    
    t1 = time.perf_counter()
    times_view2.append(t1 - t0)

print("Execution finished.")

# --- مرحله ۷: مصورسازی (رسم نمودار) ---
print("Plotting results...")

# محاسبه میانگین زمان‌ها
mean_view1 = sum(times_view1) / len(times_view1)
mean_view2 = sum(times_view2) / len(times_view2)

print(f"Average Time View 1 (Sort by Freq): {mean_view1:.6f} sec")
print(f"Average Time View 2 (Sort by LastID): {mean_view2:.6f} sec")

# ایجاد نمودار
plt.figure(figsize=(12, 6))

# محور X: شماره کوئری‌ها
x_axis = range(len(queries))

# رسم نقاط دیدگاه ۱ (آبی)
plt.scatter(x_axis, times_view1, color='blue', alpha=0.5, s=2, label='View 1: Sort by Freq (Length)')
# خط میانگین دیدگاه ۱
plt.axhline(y=mean_view1, color='blue', linestyle='-', linewidth=2, label=f'Mean View 1: {mean_view1:.6f}s')

# رسم نقاط دیدگاه ۲ (قرمز)
plt.scatter(x_axis, times_view2, color='red', alpha=0.5, s=2, label='View 2: Sort by Last DocID')
# خط میانگین دیدگاه ۲
plt.axhline(y=mean_view2, color='red', linestyle='--', linewidth=2, label=f'Mean View 2: {mean_view2:.6f}s')

plt.title('Query Optimization Comparison: Sort by Length vs Sort by Last DocID')
plt.xlabel('Query ID')
plt.ylabel('Response Time (seconds)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.3)

# نمایش نمودار
plt.show()