import React from 'react';
import { createRoot } from 'react-dom/client';
import App from './App';
import StaticDemo from './StaticDemo';
import { isStaticDemo } from './publication';
import './styles.css';

createRoot(document.getElementById('root')!).render(<React.StrictMode>{isStaticDemo ? <StaticDemo /> : <App />}</React.StrictMode>);
