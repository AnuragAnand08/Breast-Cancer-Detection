# Git Commands — Complete Reference

## 1. First-Time Setup (run once on your machine)
```bash
git config --global user.name "Your Name"
git config --global user.email "your@email.com"
git config --global core.editor "code --wait"   # VS Code as editor
```

## 2. Initialize Repository
```bash
cd breast-cancer-detection
git init
git add .
git status         # verify all files are staged
git commit -m "feat: initial project — full ML pipeline for breast cancer detection"
```

## 3. Connect to GitHub
```bash
# Create repo on github.com first (no README, no .gitignore — you already have them)
git remote add origin https://github.com/YOUR_USERNAME/breast-cancer-detection.git
git branch -M main
git push -u origin main
```

## 4. Daily Development Workflow
```bash
git status                         # see what changed
git diff                           # see exact changes
git add src/models.py              # stage specific file
git add .                          # stage all changes
git commit -m "feat: add XGBoost model"
git push                           # push to GitHub
```

## 5. Branch Workflow (recommended for features)
```bash
git checkout -b feat/shap-explainability   # create + switch to branch
# ... make changes ...
git add .
git commit -m "feat: add SHAP waterfall plots"
git push origin feat/shap-explainability
# Create Pull Request on GitHub, then merge
git checkout main
git pull
git branch -d feat/shap-explainability     # delete local branch
```

## 6. Tagging Releases
```bash
git tag -a v1.0.0 -m "Release v1.0.0 — baseline pipeline, 98.25% accuracy"
git push origin v1.0.0
```

## 7. Undo Changes
```bash
git restore src/models.py          # discard unstaged changes to a file
git restore --staged src/models.py # unstage a file
git revert HEAD                    # undo last commit (safe, keeps history)
git reset --soft HEAD~1            # undo last commit (keep changes staged)
```

## 8. View History
```bash
git log --oneline --graph          # visual commit tree
git log --author="Anurag"          # filter by author
git show <commit-hash>             # see a specific commit
```
