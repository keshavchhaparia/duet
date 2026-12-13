import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export const cn = (...inputs: ClassValue[]) => twMerge(clsx(inputs));

// How many options still read as quick replies; more, or long ones, read better as a list.
export const QUICK_REPLIES_MAX = 6;
export const QUICK_REPLY_MAX_CHARS = 24;

// How far ahead the date picker offers days to tap.
export const DAYS_AHEAD = 14;
