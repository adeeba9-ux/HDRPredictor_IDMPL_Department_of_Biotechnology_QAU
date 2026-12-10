#!/usr/bin/env python3
"""
Search for Dr. Muhammad Ali's HIV publications and generate direct links
Department of Biotechnology, Quaid-i-Azam University
"""

import os
import time
import csv
import webbrowser
from Bio import Entrez, Medline

# ============================================================
# CONFIGURATION
# ============================================================
Entrez.email = "adeeba_fatima9@example.com"
Entrez.tool = "HIV_Resistance_Project"

output_dir = "references/"
os.makedirs(output_dir, exist_ok=True)

# ============================================================
# SEARCH PUBMED FOR DR. ALI'S HIV PAPERS
# ============================================================
print("=" * 70)
print("🔍 Searching for Dr. Muhammad Ali's HIV publications")
print("=" * 70)

# Comprehensive search for Dr. Ali's HIV papers
search_terms = [
    # Primary: Ali M[Author] + HIV + QAU
    '(Ali M[Author]) AND (HIV[Title] OR "Human Immunodeficiency Virus"[Title]) AND (QAU[Affiliation] OR "Quaid-i-Azam"[Affiliation])',
    
    # Secondary: Ali M[Author] + HIV + Pakistan (broader)
    '(Ali M[Author]) AND (HIV[Title] OR "Human Immunodeficiency Virus"[Title]) AND Pakistan[Affiliation]',
    
    # Tertiary: Specific co-authors
    '(Ali M[Author]) AND (HIV[Title]) AND (Zubair[Author] OR Zeb[Author] OR Rashid[Author] OR Idrees[Author])',
]

all_pmids = []

for search_term in search_terms:
    print(f"\n📝 Searching: {search_term[:50]}...")
    try:
        handle = Entrez.esearch(db="pubmed", term=search_term, retmax=100)
        record = Entrez.read(handle)
        handle.close()
        
        pmids = record["IdList"]
        print(f"   Found {len(pmids)} articles")
        all_pmids.extend(pmids)
        time.sleep(0.5)
    except Exception as e:
        print(f"   Error: {e}")

# Remove duplicates
all_pmids = list(set(all_pmids))
print(f"\n✅ Total unique articles found: {len(all_pmids)}")

# ============================================================
# FETCH ARTICLE DETAILS WITH LINKS
# ============================================================
print("\n" + "=" * 70)
print("📄 Fetching article details with links")
print("=" * 70)

articles = []

for i, pmid in enumerate(all_pmids, 1):
    try:
        print(f"[{i}/{len(all_pmids)}] Processing PMID {pmid}...", end=" ")
        
        handle = Entrez.efetch(db="pubmed", id=pmid, rettype="medline", retmode="text")
        records = Medline.parse(handle)
        
        for record in records:
            title = record.get("TI", "No title")
            journal = record.get("TA", "Unknown")
            year = record.get("DP", "Unknown")[:4]
            authors = record.get("AU", [])
            affiliation = record.get("AD", "Unknown")
            
            # Extract DOI if available
            doi = ""
            for field in record.keys():
                if field == "AID":
                    for aid in record.get("AID", []):
                        if "[doi]" in aid:
                            doi = aid.replace(" [doi]", "")
                            break
            
            # Generate all links
            links = {
                'pubmed_url': f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                'pmc_url': f"https://www.ncbi.nlm.nih.gov/pmc/articles/pmid/{pmid}/",
                'doi_url': f"https://doi.org/{doi}" if doi else "",
                'scholar_url': f"https://scholar.google.com/scholar?q={title.replace(' ', '+')}",
                'pdf_direct': f"https://www.ncbi.nlm.nih.gov/pmc/articles/pmid/{pmid}/pdf/" if doi else ""
            }
            
            articles.append({
                'pmid': pmid,
                'title': title,
                'journal': journal,
                'year': year,
                'authors': ', '.join(authors[:5]),
                'affiliation': affiliation[:100] if affiliation else "Unknown",
                'doi': doi,
                'pubmed_url': links['pubmed_url'],
                'pmc_url': links['pmc_url'],
                'doi_url': links['doi_url'],
                'scholar_url': links['scholar_url'],
                'pdf_direct': links['pdf_direct']
            })
            
            print(f"✓ {title[:40]}...")
            handle.close()
            
        time.sleep(0.5)
        
    except Exception as e:
        print(f"✗ Error: {e}")

# ============================================================
# SAVE CSV WITH LINKS
# ============================================================
print("\n" + "=" * 70)
print("💾 Saving article list with links")
print("=" * 70)

csv_file = os.path.join(output_dir, "dr_ali_hiv_publications_with_links.csv")
with open(csv_file, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=[
        'pmid', 'title', 'journal', 'year', 'authors',
        'affiliation', 'doi', 'pubmed_url', 'pmc_url', 'doi_url', 'scholar_url', 'pdf_direct'
        'pmid', 'title', 'journal', 'year', 'authors', 
        'doi', 'pubmed_url', 'pmc_url', 'doi_url', 'scholar_url', 'pdf_direct'
    ])
    writer.writeheader()
    for article in articles:
        writer.writerow(article)

print(f"✅ Saved {len(articles)} articles to: {csv_file}")

# ============================================================
# DISPLAY SUMMARY TABLE WITH LINKS
# ============================================================
print("\n" + "=" * 70)
print("📊 PUBLICATIONS SUMMARY (with links)")
print("=" * 70)
print(f"{'Year':<6} {'Title':<45} {'Journal':<20} {'Links'}")
print("-" * 70)

for article in sorted(articles, key=lambda x: x['year'], reverse=True)[:10]:
    title = article['title'][:42] + "..." if len(article['title']) > 45 else article['title']
    links = []
    if article['doi']:
        links.append("DOI")
    links.append("PubMed")
    if article['pmc_url']:
        links.append("PMC")
    
    print(f"{article['year']:<6} {title:<45} {article['journal'][:18]:<18} {', '.join(links)}")

if len(articles) > 10:
    print(f"\n... and {len(articles) - 10} more articles")

# ============================================================
# GENERATE HTML VIEWER
# ============================================================
print("\n" + "=" * 70)
print("🌐 Generating HTML viewer")
print("=" * 70)

html_file = os.path.join(output_dir, "publications_viewer.html")
with open(html_file, 'w', encoding='utf-8') as f:
    f.write("""<!DOCTYPE html>
<html>
<head>
    <title>Dr. Muhammad Ali - HIV Publications</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }
        h1 { color: #2c3e50; }
        table { width: 100%; border-collapse: collapse; background: white; }
        th { background: #2c3e50; color: white; padding: 10px; text-align: left; }
        td { padding: 10px; border-bottom: 1px solid #ddd; }
        tr:hover { background: #f0f0f0; }
        .links a { margin-right: 10px; color: #3498db; text-decoration: none; }
        .links a:hover { text-decoration: underline; }
        .year { font-weight: bold; color: #2c3e50; }
    </style>
</head>
<body>
    <h1>🧬 Dr. Muhammad Ali - HIV Publications</h1>
    <p>Department of Biotechnology, Quaid-i-Azam University</p>
    <p><strong>Total articles found:</strong> """ + str(len(articles)) + """</p>
    <table>
        <tr>
            <th>Year</th>
            <th>Title</th>
            <th>Journal</th>
            <th>Links</th>
        </tr>
""")

    for article in sorted(articles, key=lambda x: x['year'], reverse=True):
        links_html = ""
        if article['doi']:
            links_html += f'<a href="https://doi.org/{article["doi"]}" target="_blank">DOI</a> '
        if article['pubmed_url']:
            links_html += f'<a href="{article["pubmed_url"]}" target="_blank">PubMed</a> '
        if article['pmc_url']:
            links_html += f'<a href="{article["pmc_url"]}" target="_blank">PMC</a> '
        if article['scholar_url']:
            links_html += f'<a href="{article["scholar_url"]}" target="_blank">Scholar</a> '
        
        f.write(f"""
        <tr>
            <td class="year">{article['year']}</td>
            <td>{article['title']}</td>
            <td>{article['journal']}</td>
            <td class="links">{links_html}</td>
        </tr>
""")

    f.write("""
    </table>
</body>
</html>
""")

print(f"✅ HTML viewer saved to: {html_file}")

# ============================================================
# SAVE DOWNLOADABLE LINKS FILE
# ============================================================
links_file = os.path.join(output_dir, "download_links.txt")
with open(links_file, 'w') as f:
    f.write("=" * 70 + "\n")
    f.write("Dr. Muhammad Ali - HIV Publications - Download Links\n")
    f.write("=" * 70 + "\n\n")
    
    for article in sorted(articles, key=lambda x: x['year'], reverse=True):
        f.write(f"PMID: {article['pmid']}\n")
        f.write(f"Title: {article['title']}\n")
        f.write(f"Year: {article['year']}\n")
        f.write(f"Journal: {article['journal']}\n")
        if article['doi']:
            f.write(f"DOI: {article['doi']}\n")
        f.write("Links:\n")
        f.write(f"  PubMed:  {article['pubmed_url']}\n")
        if article['pmc_url']:
            f.write(f"  PMC:     {article['pmc_url']}\n")
        if article['doi']:
            f.write(f"  DOI:     {article['doi_url']}\n")
        f.write(f"  Scholar: {article['scholar_url']}\n")
        f.write("-" * 50 + "\n\n")

print(f"✅ Download links saved to: {links_file}")

# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "=" * 70)
print("✅ COMPLETE!")
print("=" * 70)
print(f"📊 Total articles found: {len(articles)}")
print(f"\n📁 Files saved to: {output_dir}")
print(f"   1. {csv_file}")
print(f"   2. {html_file}")
print(f"   3. {links_file}")
print("\n" + "=" * 70)
print("📖 To view the article list:")
print(f"   Open in browser: {html_file}")
print(f"   Or view CSV: {csv_file}")
print("\n📥 To download a PDF, click the 'PMC' link and look for 'PDF'")
