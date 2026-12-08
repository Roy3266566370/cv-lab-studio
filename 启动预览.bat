@echo off
chcp 65001 >nul
cd /d %~dp0
title CV-Lab Studio 预览服务器

echo ============================================
echo   CV-Lab Studio 计算机视觉算法可视化平台
echo ============================================
echo.

if not exist dist\index.html (
  echo [首次运行] 未找到 dist 构建产物，正在执行 npm run build ...
  echo.
  call npm run build
  if errorlevel 1 (
    echo.
    echo [错误] 构建失败，请检查上方报错信息。
    pause
    exit /b 1
  )
)

echo 正在启动静态预览服务器...
echo 浏览器将自动打开 http://localhost:4173/
echo.
echo [注意] 请勿关闭本窗口，关闭即停止服务。
echo ============================================
echo.

start "" http://localhost:4173/
call npm run preview

pause
