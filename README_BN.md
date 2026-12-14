# GOAL IQ Mobile V1 — Android ফোন দিয়ে ব্যবহার

এটি প্রথমে একটি **PWA prototype** (ওয়েব অ্যাপ)। এখনই APK বা live prediction নয়। এতে fictional demo card আছে, যাতে UI পরীক্ষা করা যায়। বাস্তব ম্যাচ/odds দেখায় না।

## Android ফোন থেকে ফ্রি publish করার সহজ পথ
1. ZIP extract করার জন্য ফোনে Files অ্যাপ ব্যবহার করুন।
2. GitHub account খুলুন বা sign in করুন: https://github.com
3. GitHub-এ নতুন Public repository তৈরি করুন, নাম দিন `goal-iq`.
4. Repository-তে **Add file → Upload files** দিয়ে ZIP-এর ভেতরের `index.html`, `manifest.webmanifest`, `sw.js` এবং `README_BN.md` আপলোড করুন (ZIP ফাইলটি নিজে নয়; ভেতরের ফাইলগুলো)।
5. Commit changes চাপুন।
6. Repository → Settings → Pages → Deploy from a branch → `main` → `/ (root)` → Save.
7. GitHub Pages URL তৈরি হলে Android Chrome-এ খুলুন।
8. Chrome menu (⋮) → **Add to Home screen** বা **Install app** চাপুন।

## পরবর্তী ধাপ
- API provider বাছাই ও coverage যাচাই
- Backend proxy (API key গোপন রাখতে হবে)
- Fixture + historical statistics ingestion
- BTTS এবং Over 1.5 আলাদা model
- Chronological backtesting, calibration, pick settlement
- 3.00 combined odds builder with NO PICK guardrail

## সতর্কতা
85% win rate, সপ্তাহে ৫ দিন জয় বা লাভ নিশ্চিত করা যায় না। 3.00 combined odds-এর জন্য দুর্বল ম্যাচ জোর করে যোগ করা হবে না। Historical testing ছাড়া confidence percentage দেখানো হবে না।


## Installability update (V1.1)
Upload the updated index.html, manifest.webmanifest, sw.js and icon-192.png and icon-512.png to the repository root. Keep the files in the same paths. Then wait for GitHub Pages to deploy and refresh the site.
