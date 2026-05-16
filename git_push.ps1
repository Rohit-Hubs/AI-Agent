# Git Push Script (Updated)
# 1. Handle embedded repository (remove its .git folder and re-add files)
Remove-Item -Path "memory-agent\.git" -Recurse -Force -ErrorAction SilentlyContinue
git rm -r --cached memory-agent
git add memory-agent

# 2. Rename branch to main
git branch -M main

# 3. Commit and Push
git add .
git commit -m "🚀 Advanced Memory Agent: Added Web Search, Autonomous Reflection, and Rich UI"
git push -u origin main
