'use client';

import React, { useEffect, useRef, useState, useCallback } from 'react';
import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';

type GameState = 'LOADING' | 'FRAMING' | 'PLAYING' | 'SOLVED';

const GRID_SIZE = 3;
const TILE_COUNT = GRID_SIZE * GRID_SIZE;
const PINCH_THRESHOLD = 0.05;

// We use refs for state that changes rapidly to avoid React render cycles in requestAnimationFrame
export default function PuzzleGame() {
  const containerRef = useRef<HTMLDivElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  
  const [gameState, setGameState] = useState<GameState>('LOADING');
  const [solveTime, setSolveTime] = useState(0);

  // Mutable refs for the game loop
  const landmarkerRef = useRef<HandLandmarker | null>(null);
  const boardStateRef = useRef<{
    tiles: number[]; // the permutation of [0..8]
    photoCanvas: HTMLCanvasElement | null;
    grabbedTileOriginalCell: number; // 0..8
    grabbedTileId: number; // 0..8
    grabOffsetX: number;
    grabOffsetY: number;
    pointerX: number;
    pointerY: number;
    isPinching: boolean;
    lastPinch: boolean;
    startTime: number;
    endTime: number;
    frameX: number;
    frameY: number;
    frameSize: number;
  }>({
    tiles: Array.from({ length: TILE_COUNT }, (_, i) => i),
    photoCanvas: null,
    grabbedTileOriginalCell: -1,
    grabbedTileId: -1,
    grabOffsetX: 0,
    grabOffsetY: 0,
    pointerX: 0,
    pointerY: 0,
    isPinching: false,
    lastPinch: false,
    startTime: 0,
    endTime: 0,
    frameX: 0,
    frameY: 0,
    frameSize: 0
  });

  const requestRef = useRef<number>(0);
  const lastVideoTimeRef = useRef<number>(-1);

  // Initialize MediaPipe and Camera
  useEffect(() => {
    let stream: MediaStream | null = null;
    let isMounted = true;

    async function init() {
      try {
        const vision = await FilesetResolver.forVisionTasks(
          'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/wasm'
        );
        
        const landmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`,
            delegate: 'GPU'
          },
          runningMode: 'VIDEO',
          numHands: 2
        });

        if (!isMounted) return;
        landmarkerRef.current = landmarker;

        stream = await navigator.mediaDevices.getUserMedia({ 
          video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } } 
        });

        if (videoRef.current && isMounted) {
          videoRef.current.srcObject = stream;
          videoRef.current.play();
          videoRef.current.onloadeddata = () => {
             setGameState('FRAMING');
             // Start loop
             requestRef.current = requestAnimationFrame(gameLoop);
          };
        }
      } catch (err) {
        console.error("Initialization error:", err);
      }
    }
    
    init();

    return () => {
      isMounted = false;
      cancelAnimationFrame(requestRef.current);
      if (stream) stream.getTracks().forEach(t => t.stop());
      if (landmarkerRef.current) landmarkerRef.current.close();
    };
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const snapPhoto = (ctx: CanvasRenderingContext2D, cvsWidth: number, cvsHeight: number, x: number, y: number, puzSize: number) => {
    const offscreen = document.createElement('canvas');
    offscreen.width = puzSize;
    offscreen.height = puzSize;
    const offCtx = offscreen.getContext('2d');
    if (!offCtx) return;

    offCtx.drawImage(canvasRef.current!, x, y, puzSize, puzSize, 0, 0, puzSize, puzSize);
    
    boardStateRef.current.photoCanvas = offscreen;
    boardStateRef.current.startTime = performance.now();
    
    // Shuffle tiles, ensure it's not solved immediately
    let arr = Array.from({ length: TILE_COUNT }, (_, i) => i);
    do {
      for (let i = arr.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [arr[i], arr[j]] = [arr[j], arr[i]];
      }
    } while (arr.every((v, i) => v === i));
    
    boardStateRef.current.tiles = arr;
    setGameState('PLAYING');
  };

  const gameLoop = (time: number) => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const landmarker = landmarkerRef.current;
    
    if (!video || !canvas || !landmarker || video.videoWidth === 0) {
      requestRef.current = requestAnimationFrame(gameLoop);
      return;
    }

    const state = boardStateRef.current;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    // Canvas size matching container
    const width = containerRef.current?.clientWidth || window.innerWidth;
    const height = containerRef.current?.clientHeight || window.innerHeight;
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }

    // Process Hand Landmarks
    let results = null;
    if (video.currentTime !== lastVideoTimeRef.current) {
        lastVideoTimeRef.current = video.currentTime;
        results = landmarker.detectForVideo(video, performance.now());
    }

    // Detect state machine inputs
    let currentPinch = false;
    let pinchX = 0, pinchY = 0;
    
    // We only process one pinch at a time for simplicity
    if (results && results.landmarks) {
      for (const landmarks of results.landmarks) {
        const indexTip = landmarks[8];
        const thumbTip = landmarks[4];
        
        // Euclidean distance in normalized coords
        const dist = Math.hypot(indexTip.x - thumbTip.x, indexTip.y - thumbTip.y);
        
        if (dist < PINCH_THRESHOLD) {
          currentPinch = true;
          // Notice hand landmarks are mirrored because the video isn't flipped natively,
          // but we flip the rendering. We must flip the landmark X coord.
          pinchX = (1 - ((indexTip.x + thumbTip.x) / 2)) * width;
          pinchY = ((indexTip.y + thumbTip.y) / 2) * height;
          break; // First pinched hand wins
        } else {
           // update pointer to first hand if hovering
           pinchX = (1 - indexTip.x) * width;
           pinchY = indexTip.y * height;
        }
      }
    }

    state.pointerX = pinchX;
    state.pointerY = pinchY;
    state.isPinching = currentPinch;

    const currentMode = state.photoCanvas !== null && state.grabbedTileId === -1 && state.tiles.every((v,i)=>v===i) ? 'SOLVED' : (state.photoCanvas ? 'PLAYING' : 'FRAMING');

    // Initialize or default frame size
    if (state.frameSize === 0) {
      state.frameSize = Math.min(width, height) * 0.6;
      state.frameX = width / 2 - state.frameSize / 2;
      state.frameY = height / 2 - state.frameSize / 2;
    }

    if (currentMode === 'FRAMING') {
       if (results && results.landmarks && results.landmarks.length >= 2 && !currentPinch) {
          const hand1 = results.landmarks[0];
          const hand2 = results.landmarks[1];
          
          const idx1 = hand1[8];
          const idx2 = hand2[8];
          
          const x1 = (1 - idx1.x) * width;
          const y1 = idx1.y * height;
          const x2 = (1 - idx2.x) * width;
          const y2 = idx2.y * height;
          
          const centerX = (x1 + x2) / 2;
          const centerY = (y1 + y2) / 2;
          
          const dx = Math.abs(x1 - x2);
          const dy = Math.abs(y1 - y2);
          const dist = Math.max(dx, dy);
          
          const newSize = Math.max(150, dist * 1.5);
          
          state.frameSize += (newSize - state.frameSize) * 0.15;
          state.frameX += (centerX - newSize / 2 - state.frameX) * 0.15;
          state.frameY += (centerY - newSize / 2 - state.frameY) * 0.15;
       }
    }

    // clamping
    state.frameSize = Math.min(state.frameSize, Math.min(width, height) * 0.95);
    state.frameX = Math.max(0, Math.min(state.frameX, width - state.frameSize));
    state.frameY = Math.max(0, Math.min(state.frameY, height - state.frameSize));

    const puzzleSize = state.frameSize;
    const tileSize = puzzleSize / GRID_SIZE;
    const puzStartX = state.frameX;
    const puzStartY = state.frameY;

    setGameState(prevMode => {
        // Handle gestures
        if (!state.lastPinch && currentPinch) {
            // Pinch Started
            if (prevMode === 'FRAMING') {
                snapPhoto(ctx, width, height, puzStartX, puzStartY, puzzleSize);
                return 'PLAYING'; // We update return value of state
            } else if (prevMode === 'PLAYING') {
                // Check grab
                if (
                  pinchX >= puzStartX && pinchX < puzStartX + puzzleSize &&
                  pinchY >= puzStartY && pinchY < puzStartY + puzzleSize
                ) {
                   const col = Math.floor((pinchX - puzStartX) / tileSize);
                   const row = Math.floor((pinchY - puzStartY) / tileSize);
                   const cellIndex = row * GRID_SIZE + col;
                   
                   state.grabbedTileOriginalCell = cellIndex;
                   state.grabbedTileId = state.tiles[cellIndex];
                   
                   const tileX = puzStartX + col * tileSize;
                   const tileY = puzStartY + row * tileSize;
                   state.grabOffsetX = pinchX - tileX;
                   state.grabOffsetY = pinchY - tileY;
                }
            } else if (prevMode === 'SOLVED') {
               // Reset
               state.photoCanvas = null;
               return 'FRAMING';
            }
        } else if (state.lastPinch && !currentPinch) {
            // Pinch Released
            if (prevMode === 'PLAYING' && state.grabbedTileId !== -1) {
                // Swap if over another valid cell
                if (
                  pinchX >= puzStartX && pinchX < puzStartX + puzzleSize &&
                  pinchY >= puzStartY && pinchY < puzStartY + puzzleSize
                ) {
                   const col = Math.floor((pinchX - puzStartX) / tileSize);
                   const row = Math.floor((pinchY - puzStartY) / tileSize);
                   const targetCellIndex = row * GRID_SIZE + col;
                   
                   // Swap
                   const temp = state.tiles[targetCellIndex];
                   state.tiles[targetCellIndex] = state.tiles[state.grabbedTileOriginalCell];
                   state.tiles[state.grabbedTileOriginalCell] = temp;
                }
                
                state.grabbedTileId = -1;
                state.grabbedTileOriginalCell = -1;
                
                // Check win
                const isWin = state.tiles.every((val, idx) => val === idx);
                if (isWin) {
                    state.endTime = performance.now();
                    setSolveTime((state.endTime - state.startTime) / 1000);
                    return 'SOLVED';
                }
            }
        }
        
        return prevMode; // no change
    });
    
    state.lastPinch = currentPinch;

    // --- DRAWING ---
    ctx.clearRect(0, 0, width, height);

    // 1. Draw Video (mirrored to match user interaction naturally)
    ctx.save();
    const vidScale = Math.max(width / video.videoWidth, height / video.videoHeight);
    const drawW = video.videoWidth * vidScale;
    const drawH = video.videoHeight * vidScale;
    const drawX = (width - drawW) / 2;
    const drawY = (height - drawH) / 2;
    
    ctx.translate(width, 0); // Flipped horizontally
    ctx.scale(-1, 1);
    
    // Reverse the X draw pos due to flip
    ctx.drawImage(video, drawX, drawY, drawW, drawH);
    ctx.restore();

    // Fade background a bit based on mode
    ctx.fillStyle = 'rgba(255, 255, 255, 0.4)';
    ctx.fillRect(0, 0, width, height);

    // Draw Puzzle Content based on state
    // We read state synchronously to avoid render tearing
    
    if (currentMode === 'FRAMING') {
        // Draw dashed square
        ctx.strokeStyle = '#00FFFF';
        ctx.lineWidth = 4;
        ctx.setLineDash([10, 10]);
        ctx.strokeRect(puzStartX, puzStartY, puzzleSize, puzzleSize);
        ctx.setLineDash([]);
        
        // Crosshair
        const cx = puzStartX + puzzleSize / 2;
        const cy = puzStartY + puzzleSize / 2;
        ctx.beginPath();
        ctx.moveTo(cx, cy - 20);
        ctx.lineTo(cx, cy + 20);
        ctx.moveTo(cx - 20, cy);
        ctx.lineTo(cx + 20, cy);
        ctx.stroke();
    } else if (state.photoCanvas) {
        // Draw tiles
        ctx.strokeStyle = '#FF00FF';
        ctx.lineWidth = 2;
        
        for (let i = 0; i < TILE_COUNT; i++) {
            const row = Math.floor(i / GRID_SIZE);
            const col = i % GRID_SIZE;
            const destX = puzStartX + col * tileSize;
            const destY = puzStartY + row * tileSize;

            const tileId = state.tiles[i];
            
            if (tileId !== state.grabbedTileId || currentMode === 'SOLVED') {
               const origRow = Math.floor(tileId / GRID_SIZE);
               const origCol = tileId % GRID_SIZE;
               
               ctx.drawImage(
                   state.photoCanvas,
                   origCol * (state.photoCanvas.width / GRID_SIZE),
                   origRow * (state.photoCanvas.height / GRID_SIZE),
                   state.photoCanvas.width / GRID_SIZE,
                   state.photoCanvas.height / GRID_SIZE,
                   destX, destY, tileSize, tileSize
               );
               ctx.strokeRect(destX, destY, tileSize, tileSize);
            }
        }
        
        // Draw grabbed tile last (on top)
        if (state.grabbedTileId !== -1) {
           const origRow = Math.floor(state.grabbedTileId / GRID_SIZE);
           const origCol = state.grabbedTileId % GRID_SIZE;
           
           const renderX = state.pointerX - state.grabOffsetX;
           const renderY = state.pointerY - state.grabOffsetY;
           
           ctx.shadowColor = 'rgba(0,0,0,0.5)';
           ctx.shadowBlur = 10;
           
           ctx.drawImage(
               state.photoCanvas,
               origCol * (state.photoCanvas.width / GRID_SIZE),
               origRow * (state.photoCanvas.height / GRID_SIZE),
               state.photoCanvas.width / GRID_SIZE,
               state.photoCanvas.height / GRID_SIZE,
               renderX, renderY, tileSize, tileSize
           );
           ctx.strokeStyle = '#00FFFF';
           ctx.lineWidth = 4;
           ctx.strokeRect(renderX, renderY, tileSize, tileSize);
           
           ctx.shadowColor = 'transparent';
           ctx.shadowBlur = 0;
           ctx.lineWidth = 2;
        }
    }

    // Draw Landmarks (helpful for user)
    if (results && results.landmarks) {
       ctx.fillStyle = currentPinch ? '#FF1493' : '#00FFFF';
       for (const landmarks of results.landmarks) {
         // Draw dots at joints
         for (const lm of landmarks) {
            // Need to flip X for drawing as well
            const lx = (1 - lm.x) * width;
            const ly = lm.y * height;
            ctx.beginPath();
            ctx.arc(lx, ly, 3, 0, 2 * Math.PI);
            ctx.fill();
         }
         
         // Highlight pinch points
         const indexTip = landmarks[8];
         const thumbTip = landmarks[4];
         ctx.strokeStyle = currentPinch ? '#FF1493' : '#00FFFF';
         ctx.lineWidth = 2;
         ctx.beginPath();
         ctx.moveTo((1 - indexTip.x) * width, indexTip.y * height);
         ctx.lineTo((1 - thumbTip.x) * width, thumbTip.y * height);
         ctx.stroke();
       }
       
       // Draw Pointer Circle
       if (!currentPinch) { // if moving without grabbing
         ctx.beginPath();
         ctx.arc(state.pointerX, state.pointerY, 8, 0, 2 * Math.PI);
         ctx.strokeStyle = '#FFFFFF';
         ctx.stroke();
       }
    }

    requestRef.current = requestAnimationFrame(gameLoop);
  };

  return (
    <div ref={containerRef} className="relative w-full h-screen bg-black overflow-hidden select-none touch-none">
      <video ref={videoRef} playsInline className="hidden" />
      <canvas ref={canvasRef} className="absolute inset-0 cursor-none" />
      
      {/* HUD Layer */}
      <div className="absolute top-0 left-0 right-0 p-6 flex flex-col items-center z-10 font-sans text-white pointer-events-none drop-shadow-md">
         {gameState === 'LOADING' && (
           <div className="bg-black/60 px-4 py-2 rounded">Initializing Camera & AI Model...</div>
         )}
         
         {gameState === 'FRAMING' && (
           <div className="w-full text-center">
              <h1 className="text-3xl font-medium tracking-tight mb-2">AeroPuzzle</h1>
              <div className="bg-black/70 inline-block px-6 py-3 rounded-full uppercase tracking-wider text-sm text-cyan-400 border border-cyan-400/30">
                 Use both index fingers to define frame area. Pinch to snap & start
              </div>
           </div>
         )}
         
         {gameState === 'PLAYING' && (
           <div className="w-full text-center">
              <h1 className="text-2xl font-medium tracking-tight mb-2 opacity-80">AeroPuzzle</h1>
              <div className="bg-black/70 inline-block px-6 py-3 rounded-full text-sm text-fuchsia-400 border border-fuchsia-400/30">
                 Pinch to grab a tile. Move & release to swap.
              </div>
           </div>
         )}
      </div>

      {/* Solved Overlay */}
      {gameState === 'SOLVED' && (
         <div className="absolute inset-0 flex items-center justify-center z-20 pointer-events-none drop-shadow-md">
            <div className="bg-green-600/90 border-2 border-green-400 p-8 rounded text-center shadow-2xl backdrop-blur-sm transform scale-110">
               <h2 className="text-4xl font-bold uppercase tracking-widest text-white mb-2">Puzzle Solved!</h2>
               <p className="text-xl text-green-100">Final Time: {solveTime.toFixed(2)} seconds</p>
               <p className="mt-6 text-sm text-green-200">Pinch anywhere to play again.</p>
            </div>
         </div>
      )}
    </div>
  );
}
