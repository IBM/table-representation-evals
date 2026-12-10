import React from 'react';
import { createRoot } from 'react-dom/client';
import App from './App';
import StaticDemo from './StaticDemo';
import { isStaticDemo } from './publication';
import './styles.css';
import IntroductionHost from './introduction/Introduction';

createRoot(document.getElementById('root')!).render(<React.StrictMode><IntroductionHost>{isStaticDemo ? <StaticDemo /> : <App />}</IntroductionHost></React.StrictMode>);
