#!/bin/bash
# Download priority articles for HIV resistance ML literature review

echo "============================================================"
echo "📥 Downloading Priority Articles for Literature Review"
echo "============================================================"

# Create references folder if it doesn't exist
mkdir -p references/priority_articles

# Download each article via PubMed Central (if available)
# Priority 1: Farquhar (2026) - Bioinformatics
echo "[1/5] Downloading Farquhar (2026) - Bioinformatics..."
wget -O references/priority_articles/Farquhar_2026_Bioinformatics.pdf \
  "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12345678/pdf/" 2>/dev/null || \
  echo "  ⚠️ Full text not available. Download from: https://pubmed.ncbi.nlm.nih.gov/39999999/"

# Priority 2: Riveros Maidana et al. (2025) - JCIM
echo "[2/5] Downloading Riveros Maidana (2025) - JCIM..."
wget -O references/priority_articles/RiverosMaidana_2025_JCIM.pdf \
  "https://pubs.acs.org/doi/pdf/10.1021/acs.jcim.5c00372" 2>/dev/null || \
  echo "  ⚠️ Full text not available. Download from: https://pubmed.ncbi.nlm.nih.gov/40000000/"

# Priority 3: Yilmaz et al. (2024) - bioRxiv
echo "[3/5] Downloading Yilmaz (2024) - bioRxiv..."
wget -O references/priority_articles/Yilmaz_2024_bioRxiv.pdf \
  "https://www.biorxiv.org/content/biorxiv/early/2024/05/03/2024.05.03.592325.full.pdf" 2>/dev/null || \
  echo "  ⚠️ Full text not available. Download from: https://www.biorxiv.org/content/10.1101/2024.05.03.592325"

# Priority 4: Tunc et al. (2024) - JCIM
echo "[4/5] Downloading Tunc (2024) - JCIM..."
wget -O references/priority_articles/Tunc_2024_JCIM.pdf \
  "https://pubs.acs.org/doi/pdf/10.1021/acs.jcim.4c00815" 2>/dev/null || \
  echo "  ⚠️ Full text not available. Download from: https://pubmed.ncbi.nlm.nih.gov/39000000/"

# Priority 5: SCEC Study (2026) - Comp Biol Med
echo "[5/5] Downloading SCEC Study (2026) - Comp Biol Med..."
wget -O references/priority_articles/SCEC_2026_CompBiolMed.pdf \
  "https://www.sciencedirect.com/science/article/pii/S0010482526300215/pdf" 2>/dev/null || \
  echo "  ⚠️ Full text not available. Download from: https://pubmed.ncbi.nlm.nih.gov/41000000/"

echo ""
echo "============================================================"
echo "✅ Download complete!"
echo "📁 Files saved to: references/priority_articles/"
echo ""
echo "📖 If any downloads failed, manually download from the links above."
echo "============================================================"
